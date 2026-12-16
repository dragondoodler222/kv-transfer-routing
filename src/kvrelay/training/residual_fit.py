# End-to-end KL residual fitting loop for LowRankResidual mappers and optional model unfreezing.

import gc
import random
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import torch
from einops import rearrange
from jaxtyping import Bool, Float
from safetensors.torch import save_file  # pyright: ignore[reportUnknownVariableType]
from torch import Tensor, nn

from kvrelay.alignment import TokenAlignment
from kvrelay.files import check_identity, safetensors_metadata
from kvrelay.kvcache import RoPE, SequenceKV
from kvrelay.mappers.residual import LowRankResidual
from kvrelay.mappers.ridge import RidgeMapper
from kvrelay.training.batches import BUCKET_NAMES, length_bucket, pack_into_parts
from kvrelay.training.hf_models import (
    CausalLM,
    continuation_logits,
    key_norm_weights,
    mapped_prefix_cache,
    native_prefix_cache,
    prompt_logits,
    teacher_logprobs,
    teacher_logprobs_from_hidden,
)
from kvrelay.training.hf_models import (
    source_caches as transformers_source_caches,
)
from kvrelay.training.losses import kl_to_teacher, kl_to_teacher_per_example
from kvrelay.training.teacher_cache import TeacherCache
from kvrelay.training.trainer import ParamGroup, TrainSettings, train

# Per-part token caps for gradient accumulation; CONTINUATION_WEIGHT reflects ~20:1
# activation-to-cache memory ratio at 8B -> 32B for heaviest_step peak probing.
PART_PROMPT_TOKENS, PART_CONTINUATION_TOKENS = 16_384, 1_024
CONTINUATION_WEIGHT = 20
HELD_SOURCE_CACHE_BYTES = 4 * 1024**3
RMS_PROBE_COUNT = 12
MODEL_FILES = ("config.json", "generation_config.json")


@dataclass(frozen=True)
class FitExample:
    target: list[int]
    aligned: TokenAlignment
    length: int
    pairs: list[tuple[int, int]] | None = None
    continuation: list[int] = field(default_factory=list[int])
    scored: list[bool] | None = None
    cache_key: str | None = None
    # Read by the trained source or target natively, without a mapped cache.
    whole: bool = False

    @property
    def source_tokens(self) -> list[int]:
        return list(self.aligned.source[: self.length])

    @property
    def native(self) -> list[int]:
        return self.target[self.aligned.length :]


@dataclass(frozen=True, slots=True)
class KLTrainConfig:
    rank: int
    batch: int
    lr: float
    warmup: int
    evals: int
    weight_decay: float
    train_bias: bool
    select: str
    stratify: bool
    key_norm: bool = False
    source_train: str = "frozen"
    source_lr: float | None = None
    source_warmup: int | None = None
    source_weight_decay: float = 0.0
    target_train: str = "frozen"
    target_lr: float | None = None
    target_warmup: int | None = None
    target_weight_decay: float = 0.0
    # Share of training prompts the trained model reads whole, so it also serves native requests.
    native_share: float | None = None


class JointModule(nn.Module):
    def __init__(self, residual: LowRankResidual, extra: Sequence[nn.Module]) -> None:
        super().__init__()
        self.residual = residual
        self.extra = nn.ModuleList(extra)


def interleave_by_length(items: Sequence[FitExample], seed: int = 0) -> list[int]:
    buckets: dict[str, list[int]] = {name: [] for name in BUCKET_NAMES}
    for idx, ex in enumerate(items):
        buckets[length_bucket(len(ex.target))].append(idx)
    nonempty = [ids for ids in buckets.values() if ids]
    if len(nonempty) <= 1:
        return [
            int(i)
            for i in torch.randperm(len(items), generator=torch.Generator().manual_seed(seed))
        ]
    gen = torch.Generator().manual_seed(seed)
    shuffled = [[ids[int(i)] for i in torch.randperm(len(ids), generator=gen)] for ids in nonempty]
    # Draw from whichever bucket is furthest behind its share so every batch mirrors the length mix.
    cursors, totals = [0] * len(shuffled), [len(ids) for ids in shuffled]
    order: list[int] = []
    for _ in range(len(items)):
        best = min(
            (b for b in range(len(shuffled)) if cursors[b] < totals[b]),
            key=lambda b: cursors[b] / totals[b],
        )
        order.append(shuffled[best][cursors[best]])
        cursors[best] += 1
    return order


def scored_mask(
    batch: Sequence[FitExample], real: Bool[Tensor, "batch token"]
) -> Bool[Tensor, "batch token"]:
    if all(e.scored is None for e in batch):
        return real
    mask = real.clone()
    for row, ex in enumerate(batch):
        if ex.scored is not None:
            if len(ex.scored) != len(ex.continuation):
                raise ValueError(
                    f"scored mask length ({len(ex.scored)}) must match continuation length"
                    f" ({len(ex.continuation)})"
                )
            if not any(ex.scored):
                raise ValueError("scored mask has no active tokens")
            mask[row, : len(ex.scored)] &= torch.tensor(
                ex.scored, dtype=torch.bool, device=real.device
            )
    return mask


def unfreeze_model(
    model: nn.Module, mode: str, *, backbone_only: bool
) -> tuple[nn.Module, list[nn.Parameter]]:
    backbone = cast(nn.Module, cast(Any, model).model)
    if mode == "attn":
        layers = getattr(backbone, "layers", None)
        if not layers:
            raise ValueError("attention-only training requires model.model.layers")
        attns = nn.ModuleList()
        for layer in layers:
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                raise ValueError("attention-only training requires layer.self_attn")
            attn.requires_grad_(True)
            attns.append(attn)
        params = [p for p in attns.parameters() if p.requires_grad]
        if not params:
            raise ValueError("attention-only training found no self_attn parameters")
        return attns, params
    root: nn.Module = backbone if backbone_only else model
    root.requires_grad_(True)
    return model, [p for p in root.parameters() if p.requires_grad]


# Tokens the target reads past the prompt. A whole prompt's own read is checkpointed per layer
# like a trained source's prefill, so it counts among the prompt tokens.
def _target_read(example: FitExample) -> int:
    if example.whole:
        return len(example.continuation)
    return len(example.continuation) + max(len(example.native) - 1, 0)


def _padded_tokens(part: Sequence[FitExample]) -> tuple[int, int]:
    return (
        len(part) * max(len(e.target) for e in part),
        len(part) * max(_target_read(e) for e in part),
    )


def _fits(part: Sequence[FitExample]) -> bool:
    prompts, continuations = _padded_tokens(part)
    return prompts <= PART_PROMPT_TOKENS and continuations <= PART_CONTINUATION_TOKENS


def parts(batch: Sequence[FitExample], *, max_items: int = 16) -> list[Sequence[FitExample]]:
    return list(pack_into_parts(batch, lambda example: len(example.target), _fits, max_items))


def part_size(part: Sequence[FitExample]) -> int:
    prompts, continuations = _padded_tokens(part)
    return prompts + CONTINUATION_WEIGHT * continuations


def heaviest_part(
    examples: Sequence[FitExample], batch: int, *, max_items: int = 16
) -> list[FitExample]:
    order = [
        int(i) for i in torch.randperm(len(examples), generator=torch.Generator().manual_seed(0))
    ]

    orderings = (
        [examples[i] for i in order],
        sorted(examples, key=lambda e: (len(e.target), _target_read(e))),
        sorted(examples, key=lambda e: (_target_read(e), len(e.target))),
    )
    candidates = [
        list(part)
        for sequence in orderings
        for start in range(0, len(sequence), batch)
        for part in parts(sequence[start : start + batch], max_items=max_items)
    ]
    return max(candidates, key=part_size, default=[examples[0]])


def optimizer_standins(module: torch.nn.Module) -> list[torch.Tensor]:
    # bf16 trainable params hold fp32 master + master.grad + exp_avg + exp_avg_sq in trainer.
    out: list[torch.Tensor] = []
    for p in module.parameters():
        if not p.requires_grad:
            continue
        if p.dtype == torch.bfloat16:
            out.extend(torch.empty(p.shape, dtype=torch.float32, device=p.device) for _ in range(4))
        else:
            out.extend(torch.empty_like(p) for _ in range(2))
    return out


def heaviest_step(
    module: torch.nn.Module,
    loss: Callable[[Sequence[FitExample]], Float[torch.Tensor, ""]],
    examples: Sequence[FitExample],
    batch: int,
    *,
    max_items: int = 16,
) -> int:
    on_cuda = any(p.is_cuda for p in module.parameters())
    if on_cuda:
        torch.cuda.reset_peak_memory_stats()
    state = optimizer_standins(module)
    loss(heaviest_part(examples, batch, max_items=max_items)).backward()  # pyright: ignore[reportUnknownMemberType]
    module.zero_grad(set_to_none=True)
    del state
    peak = torch.cuda.max_memory_allocated() if on_cuda else 0
    gc.collect()
    if on_cuda:
        torch.cuda.empty_cache()
    return peak


def _pick_rms_probes(held: Sequence[FitExample], count: int) -> list[FitExample]:
    chosen = [e for e in held if len(e.target) <= 8_192][:count]
    return chosen if chosen else list(held[: min(count, len(held))])


def _target_kv_rms(
    target: CausalLM, probes: Sequence[FitExample], rope: RoPE, device: torch.device
) -> tuple[float, float]:
    k_sq, v_sq, n = 0.0, 0.0, 0
    with torch.no_grad():
        for ex in probes:
            ids = torch.tensor([ex.target[: ex.aligned.length]], device=device)
            cache = target.model(ids, use_cache=True).past_key_values
            positions = torch.arange(ex.aligned.head, ex.aligned.length, device=device)
            for layer in cache.layers:
                k = rearrange(
                    layer.keys[0, :, ex.aligned.head :], "head token dim -> token head dim"
                )
                v = rearrange(
                    layer.values[0, :, ex.aligned.head :], "head token dim -> token head dim"
                )
                k = rope.invert(k, positions)
                k_sq += float(k.float().square().sum())
                v_sq += float(v.float().square().sum())
                n += k.numel()
    return (k_sq / max(n, 1)) ** 0.5, (v_sq / max(n, 1)) ** 0.5


def _mapped_kv_rms(
    module: LowRankResidual,
    probes: Sequence[FitExample],
    get_source_kvs: Callable[[Sequence[FitExample]], list[SequenceKV]],
    device: torch.device,
    *,
    max_items: int = 16,
) -> tuple[float, float]:
    rope = module.base.target.rope
    layers = module.base.target.layers
    k_sq, v_sq, n = 0.0, 0.0, 0
    for group in parts(probes, max_items=max_items):
        kvs = get_source_kvs(group)
        indices = [torch.tensor(ex.aligned.indices, device=device) for ex in group]
        positions = [
            torch.arange(ex.aligned.head, ex.aligned.length, device=device) for ex in group
        ]
        cat_positions = torch.cat(positions)
        mapped = module.prepare(kvs, indices, positions)
        for layer in range(layers):
            k, v = mapped.layer(layer)
            k = rope.invert(k, cat_positions)
            k_sq += float(k.float().square().sum())
            v_sq += float(v.float().square().sum())
            n += k.numel()
    return (k_sq / max(n, 1)) ** 0.5, (v_sq / max(n, 1)) ** 0.5


def save_finetuned_model(
    directory: Path, stock: Path, model: CausalLM, metadata: dict[str, str]
) -> None:
    partial = directory.with_name(directory.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    for name in MODEL_FILES:
        if (stock / name).exists():
            shutil.copy(stock / name, partial / name)
    state = model.state_dict()
    if getattr(model.config, "tie_word_embeddings", False):
        state.pop("lm_head.weight", None)
    tensors = {
        name: tensor.detach().to(torch.bfloat16).contiguous().cpu()
        for name, tensor in state.items()
    }
    save_file(tensors, partial / "model.safetensors", metadata)
    check_identity(
        partial / "model.safetensors", safetensors_metadata(partial / "model.safetensors"), metadata
    )
    shutil.rmtree(directory, ignore_errors=True)
    partial.rename(directory)


# A fixed seeded draw of `share` of the training prompts, marked to be read whole.
def mark_whole(trained: Sequence[FitExample], share: float) -> list[FitExample]:
    picked = set(random.Random(0).sample(range(len(trained)), round(share * len(trained))))
    return [replace(example, whole=i in picked) for i, example in enumerate(trained)]


def train_kl_residual(
    base_mapper: RidgeMapper,
    target: CausalLM,
    teacher_head: CausalLM | nn.Linear,
    trained: Sequence[FitExample],
    held: Sequence[FitExample],
    config: KLTrainConfig,
    device: torch.device,
    *,
    frozen_sources: Callable[[Sequence[FitExample]], list[SequenceKV]] | None = None,
    trained_source: CausalLM | None = None,
    teacher_cache: TeacherCache | None = None,
    native_teacher: CausalLM | None = None,
    fp32_base: RidgeMapper | None = None,
    max_items: int = 16,
    max_steps: int | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[RidgeMapper, CausalLM | None, dict[str, object]]:
    if config.key_norm:
        scale = key_norm_weights(target)
        base_mapper = replace(base_mapper, key_scale=scale.to(base_mapper.key_weight.device))
        if fp32_base is not None:
            fp32_base = replace(fp32_base, key_scale=scale.to(fp32_base.key_weight.device))
        if log is not None:
            log(f"key norm: |w| from {scale.abs().min():.3g} to {scale.abs().max():.3g}")
    module = LowRankResidual(base_mapper, config.rank, train_bias=config.train_bias)
    layers = module.base.target.layers
    unique_heads = {tuple(e.target[: e.aligned.head]) for e in (*trained, *held)}
    if config.target_train != "frozen" and unique_heads != {()}:
        raise ValueError("target_train requires aligned head == 0 (same-tokenizer pair)")
    heads = {tokens: native_prefix_cache(target, list(tokens)) for tokens in unique_heads}

    trained_target: CausalLM | None = None
    extra_modules: list[nn.Module] = []
    extra_groups: list[ParamGroup] = []
    # Keep trainable models in bf16 eval() for FlashAttention; trainer holds fp32 master weights.
    if config.source_train != "frozen":
        assert trained_source is not None
        assert config.source_lr is not None
        mod, params = unfreeze_model(trained_source, config.source_train, backbone_only=True)
        extra_modules.append(mod)
        source_warmup = 2 * config.warmup if config.source_warmup is None else config.source_warmup
        extra_groups.append(
            ParamGroup(params, config.source_lr, source_warmup, config.source_weight_decay)
        )
    if config.target_train != "frozen":
        if teacher_cache is None:
            raise ValueError("target_train != 'frozen' requires a teacher_cache")
        assert config.target_lr is not None
        trained_target = target
        mod, params = unfreeze_model(target, config.target_train, backbone_only=False)
        extra_modules.append(mod)
        target_warmup = 2 * config.warmup if config.target_warmup is None else config.target_warmup
        extra_groups.append(
            ParamGroup(params, config.target_lr, target_warmup, config.target_weight_decay)
        )

    # The one model a recipe trains reads its share of whole prompts, by KL to its stock self
    # (`native_teacher`), so it answers native requests as it did before training.
    native_reader: CausalLM | None = None
    if config.native_share is not None:
        if (config.source_train == "frozen") == (config.target_train == "frozen"):
            raise ValueError("native_share requires exactly one of source_train and target_train")
        if unique_heads != {()}:
            raise ValueError("native_share requires aligned head == 0 (same-tokenizer pair)")
        if native_teacher is None:
            raise ValueError("native_share requires the trained model's stock native_teacher")
        native_reader = trained_source if config.source_train != "frozen" else target
        trained = mark_whole(trained, config.native_share)

    param_groups: list[ParamGroup] | None = None
    train_module: nn.Module = module
    if extra_groups:
        mapper_params = [p for p in module.parameters() if p.requires_grad]
        param_groups = [
            ParamGroup(mapper_params, config.lr, config.warmup, config.weight_decay),
            *extra_groups,
        ]
        train_module = JointModule(module, extra_modules)

    track_metrics = (
        config.stratify or config.source_train != "frozen" or config.target_train != "frozen"
    )
    rms_probes = _pick_rms_probes(held, RMS_PROBE_COUNT) if track_metrics else []
    target_rms = (
        _target_kv_rms(target, rms_probes, module.base.target.rope, device)
        if track_metrics
        else (1.0, 1.0)
    )

    def split_parts(batch: Sequence[FitExample]) -> list[Sequence[FitExample]]:
        return parts(batch, max_items=max_items)

    held_keys: set[tuple[int, ...]] = set()
    for start in range(0, len(held), config.batch):
        for part in split_parts(held[start : start + config.batch]):
            held_keys.add(tuple(id(example) for example in part))
    held_ids = {id(example) for example in held}
    cached_teacher: dict[tuple[int, ...], Tensor] = {}
    cached_sources: dict[int, SequenceKV] = {}
    cached_source_bytes = 0
    cpu = torch.device("cpu")

    def get_source_kvs(batch: Sequence[FitExample]) -> list[SequenceKV]:
        nonlocal cached_source_bytes
        if trained_source is not None:
            prompts = [example.source_tokens for example in batch]
            return transformers_source_caches(trained_source, prompts, checkpoint=True)
        assert frozen_sources is not None
        missing = [example for example in batch if id(example) not in cached_sources]
        fresh: dict[int, SequenceKV] = {}
        if missing:
            computed = frozen_sources(missing)
            for example, kv in zip(missing, computed, strict=True):
                ex_id = id(example)
                fresh[ex_id] = kv
                if ex_id in held_ids and cached_source_bytes + kv.nbytes <= HELD_SOURCE_CACHE_BYTES:
                    cached_sources[ex_id] = kv.load(cpu)
                    cached_source_bytes += kv.nbytes
        return [
            fresh[id(example)] if id(example) in fresh else cached_sources[id(example)].load(device)
            for example in batch
        ]

    def logits_pair(batch: Sequence[FitExample]) -> tuple[Tensor, Tensor, Tensor]:
        alignments = [example.aligned for example in batch]
        indices = [torch.tensor(aligned.indices, device=device) for aligned in alignments]
        lengths = [len(aligned.indices) for aligned in alignments]
        positions = [
            torch.arange(aligned.head, aligned.length, device=device) for aligned in alignments
        ]
        opening = [heads[tuple(e.target[: e.aligned.head])] for e in batch]
        continuations = [example.continuation for example in batch]
        source_kvs = get_source_kvs(batch)
        mapped = module.prepare(source_kvs, indices, positions)
        cache, past = mapped_prefix_cache(mapped, lengths, layers, opening)
        natives = [example.native for example in batch]
        logits, real = continuation_logits(target, cache, past, natives, continuations)
        return logits, teacher(batch), scored_mask(batch, real)

    def teacher(batch: Sequence[FitExample]) -> Tensor:
        key = tuple(id(example) for example in batch)
        continuations = [example.continuation for example in batch]
        if teacher_cache is not None and all(e.cache_key is not None for e in batch):
            hiddens: list[Tensor] = []
            for ex in batch:
                hidden = teacher_cache.get(cast(str, ex.cache_key), device)
                if hidden.shape[0] != len(ex.continuation):
                    raise ValueError(
                        f"cached teacher hidden length ({hidden.shape[0]}) does not match"
                        f" continuation length ({len(ex.continuation)}) for key {ex.cache_key!r}"
                    )
                hiddens.append(hidden)
            teacher_logits = teacher_logprobs_from_hidden(teacher_head, hiddens)
        elif key in cached_teacher:
            teacher_logits = cached_teacher[key].to(device)
        else:
            prompts = [example.target for example in batch]
            teacher_logits = teacher_logprobs(target, prompts, continuations)
            if key in held_keys:
                cached_teacher[key] = teacher_logits.to(cpu)
        return teacher_logits

    bucket_sums: dict[str, float] = dict.fromkeys(BUCKET_NAMES, 0.0)
    bucket_counts: dict[str, int] = dict.fromkeys(BUCKET_NAMES, 0)

    def record_bucket_values(batch: Sequence[FitExample], per_example: Tensor) -> None:
        values = cast(list[float], per_example.tolist())  # pyright: ignore[reportUnknownMemberType]
        for ex, val in zip(batch, values, strict=True):
            b = length_bucket(len(ex.target))
            bucket_sums[b] += val
            bucket_counts[b] += 1

    # Whole prompts and mapped ones weigh by their counts, as if one batch.
    def kl(batch: Sequence[FitExample]) -> Tensor:
        own = [example for example in batch if example.whole]
        if not own:
            return mapped_kl(batch)
        assert native_reader is not None
        assert native_teacher is not None
        prompts = [example.target for example in own]
        continuations = [example.continuation for example in own]
        logits, real = prompt_logits(native_reader, prompts, continuations)
        stock = teacher_logprobs(native_teacher, prompts, continuations)
        total = len(own) * kl_to_teacher(logits, stock, scored_mask(own, real))
        read = [example for example in batch if not example.whole]
        if read:
            total = total + len(read) * mapped_kl(read)
        return total / len(batch)

    def mapped_kl(batch: Sequence[FitExample]) -> Tensor:
        logits, teacher_logits, mask = logits_pair(batch)
        if (
            track_metrics
            and not torch.is_grad_enabled()
            and tuple(id(e) for e in batch) in held_keys
        ):
            per_example = kl_to_teacher_per_example(logits, teacher_logits, mask)
            record_bucket_values(batch, per_example)
            return per_example.mean()
        return kl_to_teacher(logits, teacher_logits, mask)

    def kl_and_first(batch: Sequence[FitExample]) -> tuple[float, float]:
        logits, teacher_logits, mask = logits_pair(batch)
        per_example = kl_to_teacher_per_example(logits, teacher_logits, mask)
        if track_metrics and tuple(id(e) for e in batch) in held_keys:
            record_bucket_values(batch, per_example)
        full = per_example.mean().item()
        first_idx = mask.to(torch.int64).argmax(dim=1)
        rows = torch.arange(len(batch), device=device)
        first = kl_to_teacher(
            logits[rows, first_idx][:, None, :],
            teacher_logits[rows, first_idx][:, None, :],
            mask[rows, first_idx][:, None],
        ).item()
        return full, first

    def kl_value(batch: Sequence[FitExample]) -> tuple[float, float]:
        value = kl(batch).item()
        return value, value

    def on_check(step: int) -> dict[str, float]:
        del step
        metrics: dict[str, float] = {}
        for bname in BUCKET_NAMES:
            if bucket_counts[bname] > 0:
                metrics[f"kl_{bname}"] = bucket_sums[bname] / bucket_counts[bname]
            bucket_sums[bname] = 0.0
            bucket_counts[bname] = 0
        with torch.no_grad():
            k_rms, v_rms = _mapped_kv_rms(
                module, rms_probes, get_source_kvs, device, max_items=max_items
            )
            metrics["key_rms_ratio"] = k_rms / max(target_rms[0], 1e-8)
            metrics["val_rms_ratio"] = v_rms / max(target_rms[1], 1e-8)
        return metrics

    settings = TrainSettings(
        config.batch, config.lr, config.warmup, config.evals, config.weight_decay
    )
    evaluate: Callable[[Sequence[FitExample]], tuple[float, float]] | None = None
    if config.select == "first-token":
        evaluate = kl_and_first
    elif config.select == "loss":
        evaluate = kl_value
    order = interleave_by_length(trained) if config.stratify else None
    peak = heaviest_step(train_module, kl, trained, config.batch, max_items=max_items)
    if native_reader is not None:
        # Whole prompts peak differently from mapped ones, so probe a batch of them alone too.
        every_whole = [replace(example, whole=True) for example in trained]
        whole_peak = heaviest_step(train_module, kl, every_whole, config.batch, max_items=max_items)
        peak = max(peak, whole_peak)
    if log is not None:
        log(f"heaviest batch: {peak / 2**30:.1f} GiB at peak")
    final, history = train(
        train_module,
        kl,
        trained,
        held,
        settings,
        log=log if log is not None else (lambda _: None),
        parts=split_parts,
        evaluate=evaluate,
        param_groups=param_groups,
        batch_order=order,
        on_check=on_check if track_metrics else None,
        max_steps=max_steps,
    )
    folded = module.fold_into_ridge(fp32_base)
    return (
        folded,
        trained_target,
        {
            "held_out_kl": final,
            "train_prompts": len(trained),
            "whole_prompts": sum(example.whole for example in trained),
            "heaviest_batch_gib": peak / 2**30,
            "history": history,
        },
    )
