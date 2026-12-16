# Experiment runner for KL residual updates (prompt splits, continuation/teacher caches, saving).

import json
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import fields, replace
from pathlib import Path
from typing import cast

import torch
from resin import SamplingParams
from safetensors.torch import load_file, save_file
from torch import nn

from experiments import engines
from experiments.config import ARTIFACTS
from experiments.context import Context
from experiments.data.corpora import data_identity
from experiments.fit import held_out_report, save
from experiments.fit_examples import (
    BATCH,
    CUDA,
    BaseFitData,
    ExampleSplit,
    SourcePrefill,
    examples,
    free,
)
from experiments.recipes import HELD_OUT, KL_HELD_OUT, Recipe
from kvrelay.corpus import PromptText, holding, take_splits
from kvrelay.engine.relay import Ticket
from kvrelay.evaluation.records import json_hash
from kvrelay.files import safetensors_metadata, write_atomically
from kvrelay.mappers.ridge import RidgeMapper
from kvrelay.routes import Route
from kvrelay.training.hf_models import (
    CausalLM,
    load_frozen,
    load_lm_head,
    teacher_continuation_hidden,
)
from kvrelay.training.residual_fit import (
    FitExample,
    KLTrainConfig,
    interleave_by_length,
    parts,
    save_finetuned_model,
    train_kl_residual,
)
from kvrelay.training.teacher_cache import TeacherCache

# Reserve ~6% GPU VRAM outside PyTorch's caching allocator so cuDNN SDPA can JIT dynamic shapes.
TRAIN_CUDA_MEMORY_FRACTION = 0.94
PROGRESS_SECONDS = 30


def _split_cache(
    context: Context, recipe: Recipe, held_count: int | None = None
) -> tuple[Path, dict[str, str]]:
    model = recipe.teacher_model(context)
    if held_count is not None:
        data, tag = recipe.corpus, f"base-{recipe.tokens}"
        extra = {"kind": "base", "tokens": str(recipe.tokens), "held_out": str(held_count)}
    else:
        residual = recipe.residual
        assert residual is not None
        data, tag = recipe.kl_corpus, str(residual.tokens)
        extra = {
            "tokens": str(residual.tokens),
            "held_out": str(KL_HELD_OUT),
            "after_base": str(recipe.after_base),
            "base_tokens": str(recipe.tokens) if recipe.after_base else "0",
            "base_held_out": str(HELD_OUT) if recipe.after_base else "0",
        }
    identity = context.identity([model], device=False) | extra | data_identity(data)
    digest = json_hash(identity)[:12]
    path = context.output(
        ARTIFACTS, "prompt_splits", [model], f"{data.name}-{tag}-{digest}", ".json"
    )
    return path, identity


def _write_split_cache(
    path: Path, identity: dict[str, str], prompts: tuple[list[list[int]], list[list[int]]]
) -> None:
    def encode(part: Sequence[list[int]]) -> list[dict[str, object]]:
        return [
            {"ids": list(p), "after": p.after, "scored": p.scored}
            if isinstance(p, PromptText) and p.after
            else {"ids": list(p)}
            for p in part
        ]

    payload = json.dumps(
        {"identity": identity, "train": encode(prompts[0]), "held": encode(prompts[1])}
    )
    write_atomically(path, lambda partial: partial.write_text(payload))


def _read_split_cache(
    path: Path, identity: dict[str, str]
) -> tuple[list[list[int]], list[list[int]]] | None:
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    if saved.get("identity") != identity:
        return None

    def decode(rows: Sequence[dict[str, object]]) -> list[list[int]]:
        return [
            PromptText(
                cast(list[int], row["ids"]),
                cast(list[int], row["after"]),
                cast(list[bool] | None, row.get("scored")),
            )
            if "after" in row
            else cast(list[int], row["ids"])
            for row in rows
        ]

    return decode(saved["train"]), decode(saved["held"])


def load_or_build_base_prompts(
    context: Context, recipe: Recipe, held_count: int
) -> tuple[list[list[int]], list[list[int]]]:
    base_path, base_id = _split_cache(context, recipe, held_count)
    if (cached := _read_split_cache(base_path, base_id)) is not None:
        print(f"loaded cached base prompt split from {base_path}", flush=True)
        return cached
    tokenizer = context.text(recipe.teacher_model(context)).tokenizer
    residual = recipe.residual
    if recipe.after_base and residual is not None and residual.cache_teacher:
        kl_path, kl_id = _split_cache(context, recipe)
        base_prompts, kl_prompts = take_splits(
            recipe.corpus, tokenizer, [(recipe.tokens, held_count), (residual.tokens, KL_HELD_OUT)]
        )
        _write_split_cache(base_path, base_id, base_prompts)
        _write_split_cache(kl_path, kl_id, kl_prompts)
        return base_prompts
    prompts = take_splits(recipe.corpus, tokenizer, [(recipe.tokens, held_count)])[0]
    _write_split_cache(base_path, base_id, prompts)
    return prompts


def _load_or_build_kl_prompts(
    context: Context, recipe: Recipe, base: tuple[list[list[int]], list[list[int]]]
) -> tuple[list[list[int]], list[list[int]]]:
    residual = recipe.residual
    assert residual is not None
    if recipe.shares_base:
        return base[0], base[1][:KL_HELD_OUT]
    kl_path, kl_id = _split_cache(context, recipe)
    if residual.cache_teacher and (cached := _read_split_cache(kl_path, kl_id)) is not None:
        print(f"loaded cached prompt split from {kl_path}", flush=True)
        return cached
    budget = (residual.tokens, KL_HELD_OUT)
    tokenizer = context.text(recipe.teacher_model(context)).tokenizer
    if recipe.after_base:
        _, prompts = take_splits(recipe.corpus, tokenizer, [(recipe.tokens, HELD_OUT), budget])
    else:
        prompts = take_splits(recipe.kl_corpus, tokenizer, [budget])[0]
    if residual.cache_teacher:
        _write_split_cache(kl_path, kl_id, prompts)
    return prompts


# After-base splits still skip HELD_OUT so stored captures and continuations keep identical offsets.
def kl_examples(
    context: Context, recipe: Recipe, base: tuple[list[list[int]], list[list[int]]]
) -> ExampleSplit:
    residual = recipe.residual
    assert residual is not None
    if recipe.shares_base:
        every = examples(
            context, base[0], transfer=True, native=residual.native, handoff=residual.handoff
        )
        trained = holding(every, residual.tokens, lambda e: len(e.target))
        if trained is None:
            raise SystemExit(f"{recipe.base.name}'s training prompts hold too few tokens")
        return trained, examples(
            context,
            base[1][:KL_HELD_OUT],
            transfer=True,
            native=residual.native,
            handoff=residual.handoff,
        )
    prompts = _load_or_build_kl_prompts(context, recipe, base)
    trained, held = (
        examples(context, part, transfer=True, native=residual.native, handoff=residual.handoff)
        for part in prompts
    )
    return trained, held


def _train_update(
    context: Context,
    recipe: Recipe,
    trained: list[FitExample],
    held: list[FitExample],
    *,
    teacher_cache: TeacherCache | None = None,
    max_steps: int | None = None,
) -> tuple[RidgeMapper, CausalLM | None, CausalLM | None, dict[str, object]]:
    residual = recipe.residual
    assert residual is not None
    target = load_frozen(context.path(context.pair.target), CUDA)
    # Use bf16 base W0 on cached-teacher runs for faster GEMMs; fold into fp32 base when saving.
    base_dtype = torch.bfloat16 if residual.cache_teacher else torch.float32
    base_mapper = recipe.base.load(context, base_dtype)
    trained_source = (
        load_frozen(context.path(context.pair.source), CUDA)
        if residual.source_train != "frozen"
        else None
    )
    teacher_head: CausalLM | nn.Linear = (
        load_lm_head(context.path(recipe.teacher_model(context)), CUDA)
        if residual.teacher == "source" or residual.target_train == "full"
        else target
    )
    # The stock copy of the model a native share trains, whose own answers its whole prompts keep.
    native_teacher = None
    if residual.native_share is not None:
        stock = context.pair.source if residual.source_train != "frozen" else context.pair.target
        native_teacher = load_frozen(context.path(stock), CUDA)
    config = KLTrainConfig(**{f.name: getattr(residual, f.name) for f in fields(KLTrainConfig)})
    # A trained source makes its caches in the KL loop through transformers. A frozen source
    # prefills each batch with our engine.
    source_ctx = (
        nullcontext(None) if trained_source is not None else SourcePrefill(context, trained + held)
    )
    fp32_base = (
        RidgeMapper.load(recipe.base.saved(context)) if base_dtype != torch.float32 else None
    )
    with source_ctx as prefill:
        folded, trained_target, results = train_kl_residual(
            base_mapper,
            target,
            teacher_head,
            trained,
            held,
            config,
            CUDA,
            frozen_sources=None if prefill is None else prefill.caches,
            trained_source=trained_source,
            teacher_cache=teacher_cache,
            native_teacher=native_teacher,
            fp32_base=fp32_base,
            max_items=BATCH,
            max_steps=max_steps,
            log=lambda msg: print(msg, flush=True),
        )
    return folded, trained_source, trained_target, results


def fit_residual(
    context: Context,
    recipe: Recipe,
    base: BaseFitData,
    *,
    max_steps: int | None = None,
    prep_only: bool = False,
) -> None:
    residual = recipe.residual
    assert residual is not None
    if residual.teacher == "source" and not context.text(context.pair.source).tokens_match(
        context.text(context.pair.target)
    ):
        raise SystemExit("teacher='source' requires source and target to share a tokenizer")
    start = time.perf_counter()
    trained, held = kl_examples(context, recipe, base.prompts)
    if not held:
        raise SystemExit(f"{recipe.kl_corpus.name} left no held-out prompts for KL training")
    steps = len(trained) // residual.batch
    if max(residual.warmup, 1) >= steps:
        raise SystemExit(
            f"ridge-kl warmup of {residual.warmup} steps leaves none of its {steps} steps to decay"
        )
    for role in ("source", "target"):
        if getattr(residual, f"{role}_train") != "frozen":
            warmup = residual.effective_warmup(role)
            if max(warmup, 1) >= steps:
                raise SystemExit(f"{role}_warmup of {warmup} leaves none of {steps} to decay")
    persist = max_steps is None
    if max_steps is not None and not prep_only:
        order = interleave_by_length(trained) if residual.stratify else list(range(len(trained)))
        take = min(len(trained), max_steps * residual.batch)
        trained = [trained[i] for i in order[:take]]
        held = held[: min(len(held), 16)]
    every = fill_continuations(context, recipe, trained + held, persist=persist)
    teacher_cache: TeacherCache | None = None
    if residual.cache_teacher:
        teacher_cache = cached_teacher_hiddens(context, recipe, every, persist=persist)
        every = [replace(e, cache_key=str(i)) for i, e in enumerate(every)]
    trained, held = every[: len(trained)], every[len(trained) :]
    seconds = {"data": time.perf_counter() - start}
    if prep_only:
        print(
            f"prep-only complete: {len(trained)} train + {len(held)} held prompts "
            f"in {seconds['data']:.0f} s",
            flush=True,
        )
        return

    if torch.cuda.is_available():
        torch.cuda.memory.set_per_process_memory_fraction(TRAIN_CUDA_MEMORY_FRACTION)
    try:
        mapper, trained_source, trained_target, results = _train_update(
            context, recipe, trained, held, teacher_cache=teacher_cache, max_steps=max_steps
        )
    finally:
        free()
        if torch.cuda.is_available():
            torch.cuda.memory.set_per_process_memory_fraction(1.0)
    seconds["train"] = time.perf_counter() - start - seconds["data"]
    if max_steps is not None:
        per_step = seconds["train"] / max_steps
        print(
            f"sanity check ({max_steps} steps) done in {seconds['train']:.1f} s "
            f"({per_step:.2f} s/step, est full {steps} steps: {per_step * steps / 3600:.2f} h), "
            f"peak {results['heaviest_batch_gib']:.1f} GiB",
            flush=True,
        )
        return

    source_dir = recipe.source_path(context) if trained_source is not None else None
    target_dir = recipe.target_path(context) if trained_target is not None else None

    def save_extra(metadata: dict[str, str]) -> None:
        for label, out_dir, base_model, trained_model in (
            ("source", source_dir, context.pair.source, trained_source),
            ("target", target_dir, context.pair.target, trained_target),
        ):
            if trained_model is not None and out_dir is not None:
                save_finetuned_model(out_dir, context.path(base_model), trained_model, metadata)
                print(f"saved trained {label} to {out_dir}", flush=True)

    def reported() -> dict[str, object]:
        nonlocal trained_source, trained_target
        trained_source = None
        trained_target = None
        free()
        reporting = time.perf_counter()
        report = held_out_report(
            context,
            recipe,
            mapper,
            base.held,
            source_model_path=source_dir,
            target_model_path=target_dir,
        )
        seconds["report"] = time.perf_counter() - reporting
        return (
            {"base": recipe.base.fit_id(context)}
            | results
            | {
                "seconds": seconds,
                "held_out_report": report,
            }
        )

    save(context, recipe, mapper, reported, save_extra=save_extra)
    print(f"held-out KL {results['held_out_kl']:.4f}", flush=True)


def fill_continuations(
    context: Context, recipe: Recipe, items: list[FitExample], *, persist: bool = True
) -> list[FitExample]:
    open_indices = [i for i, e in enumerate(items) if not e.continuation]
    if not open_indices:
        return items
    generated = teacher_continuations(
        context, recipe, [items[i].target for i in open_indices], persist=persist
    )
    filled = list(items)
    for idx, cont in zip(open_indices, generated, strict=True):
        filled[idx] = replace(filled[idx], continuation=cont)
    return filled


def teacher_continuations(
    context: Context, recipe: Recipe, prompts: list[list[int]], *, persist: bool = True
) -> list[list[int]]:
    residual = recipe.residual
    assert residual is not None
    data, model = recipe.kl_corpus, recipe.teacher_model(context)
    digest = json_hash(prompts)
    name = f"{data.name}-{len(prompts)}x{residual.new_tokens}-{digest[:8]}"
    path = context.output(ARTIFACTS, "continuations", [model], name, ".safetensors")
    identity = context.identity([model]) | {
        "prompts": digest,
        "new_tokens": str(residual.new_tokens),
    }
    identity |= data_identity(data)
    if path.exists() and not context.replaces(path, safetensors_metadata(path), identity):
        saved = load_file(path)
        return [saved[str(i)].tolist() for i in range(len(prompts))]

    route = Route.SOURCE if residual.teacher == "source" else Route.TARGET
    answers = _generate(context, prompts, residual.new_tokens, route)
    free()
    if persist:
        tensors = {
            str(i): torch.tensor(tokens, dtype=torch.int32) for i, tokens in enumerate(answers)
        }
        write_atomically(path, lambda partial: save_file(tensors, partial, identity))
    return answers


def cached_teacher_hiddens(
    context: Context, recipe: Recipe, items: list[FitExample], *, persist: bool = True
) -> TeacherCache:
    residual = recipe.residual
    assert residual is not None
    data, model = recipe.kl_corpus, recipe.teacher_model(context)
    pair_digest = json_hash([[e.target, e.continuation] for e in items])
    name = f"{data.name}-{len(items)}x{residual.new_tokens}-{pair_digest[:8]}"
    path = context.output(ARTIFACTS, "teacher_hiddens", [model], name, ".safetensors")
    identity = (
        context.identity([model])
        | {"pairs": pair_digest, "new_tokens": str(residual.new_tokens)}
        | data_identity(data)
    )
    if path.exists():
        saved_meta = safetensors_metadata(path)
        if not context.replaces(path, saved_meta, identity):
            if "keys" not in saved_meta:
                if not context.replace:
                    raise SystemExit(
                        f"{path} uses the legacy sharded format; pass --replace to rebuild"
                    )
            else:
                cache = TeacherCache.open(path)
                if len(cache) != len(items):
                    if not context.replace:
                        raise SystemExit(
                            f"{path} holds {len(cache)} examples, expected {len(items)};"
                            " pass --replace to rebuild"
                        )
                else:
                    print(f"mmap-loaded cached teacher hiddens from {path}", flush=True)
                    return cache

    print(f"computing teacher hiddens for {len(items)} examples...", flush=True)
    teacher = load_frozen(context.path(model), CUDA)
    hidden_dim = int(teacher.lm_head.weight.shape[1])
    keys = [str(i) for i in range(len(items))]
    offsets = [0]
    for e in items:
        offsets.append(offsets[-1] + len(e.continuation))
    h_buf = torch.empty((offsets[-1], hidden_dim), dtype=torch.bfloat16)

    start = last = time.perf_counter()
    indexed = sorted(range(len(items)), key=lambda i: len(items[i].target))
    done = cursor = 0
    while cursor < len(indexed):
        batch_ids = indexed[cursor : cursor + BATCH]
        cursor += len(batch_ids)
        batch_examples = [items[i] for i in batch_ids]
        by_id = {id(e): idx for idx, e in zip(batch_ids, batch_examples, strict=True)}
        for sub in parts(batch_examples, max_items=BATCH):
            sub_indices = [by_id[id(e)] for e in sub]
            computed = teacher_continuation_hidden(
                teacher, [e.target for e in sub], [e.continuation for e in sub]
            )
            for idx, h in zip(sub_indices, computed, strict=True):
                h_buf[offsets[idx] : offsets[idx + 1]] = h.to("cpu")
            done += len(sub)
        if time.perf_counter() - last >= PROGRESS_SECONDS:
            last = time.perf_counter()
            print(
                f"teacher hiddens: {done} of {len(items)} in {time.perf_counter() - start:.0f} s",
                flush=True,
            )
    del teacher
    free()
    print(
        f"teacher hiddens: {done} of {len(items)} in {time.perf_counter() - start:.0f} s",
        flush=True,
    )
    if not persist:
        return TeacherCache.from_tensors(keys, offsets, h_buf, metadata=identity)
    return TeacherCache.save(path, keys, offsets, h_buf, metadata=identity)


def _generate(
    context: Context, prompts: list[list[int]], new_tokens: int, route: Route = Route.TARGET
) -> list[list[int]]:
    model = context.pair.source if route == Route.SOURCE else context.pair.target
    eos_ids = context.text(model).eos_ids
    sampling = SamplingParams(max_output_tokens=new_tokens, temperature=0.0, stop_token_ids=eos_ids)
    tickets = [Ticket(prompt, route, sampling) for prompt in prompts]
    start = last = time.perf_counter()

    def report() -> None:
        done = sum(ticket.lease is not None and ticket.lease.done for ticket in tickets)
        tokens = sum(len(ticket.tokens) for ticket in tickets)
        print(
            f"teacher answers: {done} of {len(tickets)} done, "
            f"{tokens} tokens in {time.perf_counter() - start:.0f} s",
            flush=True,
        )

    def progress() -> None:
        nonlocal last
        if time.perf_counter() - last >= PROGRESS_SECONDS:
            last = time.perf_counter()
            report()

    with engines.relay(context, [route]) as relay:
        for ticket in tickets:
            relay.submit(ticket)
        relay.run(progress)
    report()
    return [list(ticket.tokens) for ticket in tickets]
