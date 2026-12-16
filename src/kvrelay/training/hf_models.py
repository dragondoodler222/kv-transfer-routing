# Frozen bf16 transformers target (SDPA) for KL training through mapped DynamicCaches.

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from jaxtyping import BFloat16, Bool, Float, Int
from safetensors import safe_open
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import (
    AutoModelForCausalLM,
    DynamicCache,
    Qwen3ForCausalLM,
    Qwen3MoeForCausalLM,
)
from transformers.masking_utils import create_causal_mask

from kvrelay.kvcache import SequenceKV
from kvrelay.mappers import MappedLayerStream

type CausalLM = Qwen3ForCausalLM | Qwen3MoeForCausalLM


def load_frozen(path: Path, device: torch.device) -> CausalLM:
    loaded = AutoModelForCausalLM.from_pretrained(  # pyright: ignore[reportUnknownMemberType]
        path, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model = cast(CausalLM, loaded)
    model.requires_grad_(False)
    return model.to(device).eval()  # pyright: ignore[reportCallIssue, reportArgumentType]


def native_prefix_cache(
    model: CausalLM, ids: list[int]
) -> list[tuple[Float[Tensor, "token head dim"], Float[Tensor, "token head dim"]]]:
    if not ids:
        return []
    # Call the decoder backbone directly (skipping the vocab unembedding lm_head) since we only
    # need the KV cache, avoiding a full [batch, token, vocab] logits allocation.
    with torch.no_grad():
        output = model.model(torch.tensor([ids], device=model.device), use_cache=True)
        cache = output.past_key_values
    by_token = "1 head token dim -> token head dim"
    return [
        (rearrange(layer.keys, by_token), rearrange(layer.values, by_token))
        for layer in cache.layers
    ]


# Packs concatenated mapped tokens and optional native heads into a right-padded DynamicCache.
def mapped_prefix_cache(
    mapped: MappedLayerStream,
    lengths: Sequence[int],
    layers: int,
    heads: Sequence[
        Sequence[tuple[Float[Tensor, "opening head dim"], Float[Tensor, "opening head dim"]]]
    ] = (),
) -> tuple[DynamicCache, Bool[Tensor, "batch past"]]:
    if not lengths or layers < 1:
        raise ValueError(
            f"a mapped cache needs prompts and layers, got {len(lengths)} and {layers}"
        )
    cache = DynamicCache()
    if not heads:
        heads = [[] for _ in lengths]
    openings = [len(head[0][0]) if head else 0 for head in heads]
    total = [opening + length for opening, length in zip(openings, lengths, strict=True)]
    longest = max(total)
    single_unpadded = len(lengths) == 1 and openings[0] == 0
    real: Tensor | None = None
    for layer in range(layers):
        keys, values = mapped.layer(layer)
        if single_unpadded:
            cache.update(
                rearrange(keys, "token head dim -> 1 head token dim"),
                rearrange(values, "token head dim -> 1 head token dim"),
                layer,
            )
        else:
            padded: list[Tensor] = []
            for kind, tensor in enumerate((keys, values)):
                rows: list[Tensor] = []
                for head, part in zip(heads, tensor.split(list(lengths)), strict=True):
                    if head:
                        part = torch.cat([head[layer][kind], part])
                    rows.append(F.pad(part, (0, 0, 0, 0, 0, longest - len(part))))
                batch = rearrange(torch.stack(rows), "batch token head dim -> batch head token dim")
                padded.append(batch)
            cache.update(padded[0], padded[1], layer)
        if real is None:
            real = _length_mask(total, keys.device)
    assert real is not None
    return cache, real


# Single-use forward pass through the frozen target returning fp32 continuation logits with a
# boolean validity mask. Per-layer checkpointing avoids retaining 64 layers of GQA repeat_kv
# copies (~60 GiB at 32K on Qwen3-32B) when transformers builds a 4D causal mask.
def continuation_logits(
    model: CausalLM,
    cache: DynamicCache,
    past: Bool[Tensor, "batch past"],
    natives: Sequence[list[int]],
    continuations: Sequence[list[int]],
    *,
    checkpoint: bool = True,
) -> tuple[Float[Tensor, "batch new vocab"], Bool[Tensor, "batch new"]]:
    device = past.device
    if not natives or len(natives) != len(continuations) or len(natives) != past.shape[0]:
        raise ValueError("natives, continuations and past must share a positive batch size")
    if any(not native for native in natives):
        raise ValueError("every row needs at least one native token")
    read = [native + c[:-1] for native, c in zip(natives, continuations, strict=True)]
    ids, real = _pad_token_ids(read, device)
    # Start RoPE positions after each row's unpadded past length while masking out cache padding.
    positions = past.sum(1, keepdim=True) + torch.arange(ids.shape[1], device=device)
    # Unpadded batch=1 omits attention_mask so SDPA stays on its Flash/cuDNN causal fast path.
    attn_mask = None if past.shape[0] == 1 else torch.cat([past, real], 1).long()
    backbone = cast(Any, model.model)
    if (
        checkpoint
        and torch.is_grad_enabled()
        and not getattr(backbone, "has_sliding_layers", False)
    ):
        hidden = _checkpointed_continuation_hidden(backbone, ids, cache, attn_mask, positions)
    else:
        hidden = model.model(
            ids,
            past_key_values=cache,
            attention_mask=attn_mask,
            position_ids=positions,
        ).last_hidden_state
    picked = _gather_continuation_hidden(hidden, [len(native) for native in natives], continuations)
    return _fp32_lm_head(model.lm_head, picked), _length_mask(
        [len(c) for c in continuations], device
    )


# continuation_logits for a model that reads each whole prompt itself rather than a mapped cache:
# how a trained source or target keeps answering native requests.
def prompt_logits(
    model: CausalLM,
    prompts: Sequence[list[int]],
    continuations: Sequence[list[int]],
) -> tuple[Float[Tensor, "batch new vocab"], Bool[Tensor, "batch new"]]:
    device = model.device
    read = [prompt + c[:-1] for prompt, c in zip(prompts, continuations, strict=True)]
    ids, real = _pad_token_ids(read, device)
    # Right padding leaves every row's positions at 0..n-1.
    positions = torch.arange(ids.shape[1], device=device)[None]
    attn_mask = None if len(read) == 1 else real.long()
    backbone = cast(Any, model.model)
    if torch.is_grad_enabled() and not getattr(backbone, "has_sliding_layers", False):
        hidden = _checkpointed_continuation_hidden(backbone, ids, None, attn_mask, positions)
    else:
        hidden = backbone(ids, attention_mask=attn_mask, use_cache=False).last_hidden_state
    picked = _gather_continuation_hidden(hidden, [len(p) for p in prompts], continuations)
    return _fp32_lm_head(model.lm_head, picked), _length_mask(
        [len(c) for c in continuations], device
    )


# Stateless per-layer prefix cache wrapper so grad checkpointing never double-appends.
class PrefixLayerCache:
    def __init__(self, keys: Tensor, values: Tensor) -> None:
        self.keys = keys
        self.values = values

    def update(
        self, keys: Tensor, values: Tensor, layer_idx: int, cache_kwargs: Any = None
    ) -> tuple[Tensor, Tensor]:
        del layer_idx, cache_kwargs
        return torch.cat([self.keys, keys], dim=2), torch.cat([self.values, values], dim=2)


# Without `cache`, each row reads only its own tokens.
def _checkpointed_continuation_hidden(
    backbone: Any,
    ids: Tensor,
    cache: DynamicCache | None,
    attn_mask: Tensor | None,
    positions: Tensor,
) -> Tensor:
    hidden: Tensor = backbone.embed_tokens(ids)
    causal_mask = create_causal_mask(
        config=backbone.config,
        inputs_embeds=hidden,
        attention_mask=attn_mask,
        past_key_values=cache,
        position_ids=positions,
    )
    cos, sin = backbone.rotary_emb(hidden, positions)

    def run_layer(
        decoder_layer: nn.Module,
        x: Tensor,
        prefix_k: Tensor | None,
        prefix_v: Tensor | None,
    ) -> Tensor:
        prefix = None
        if prefix_k is not None and prefix_v is not None:
            prefix = PrefixLayerCache(prefix_k, prefix_v)
        return cast(
            Tensor,
            decoder_layer(
                x,
                attention_mask=causal_mask,
                position_ids=positions,
                past_key_values=prefix,
                use_cache=prefix is not None,
                position_embeddings=(cos, sin),
            ),
        )

    for idx, decoder_layer in enumerate(backbone.layers):
        prefix_k: Tensor | None = None
        prefix_v: Tensor | None = None
        if cache is not None:
            layer_cache: Any = cache.layers[idx]
            prefix_k, prefix_v = layer_cache.keys, layer_cache.values
        hidden = grad_checkpoint(
            run_layer,
            decoder_layer,
            hidden,
            prefix_k,
            prefix_v,
            use_reentrant=False,
        )
    return cast(Tensor, backbone.norm(hidden))


def _teacher_picked_hidden(
    model: CausalLM, prompts: Sequence[list[int]], continuations: Sequence[list[int]]
) -> Float[Tensor, "batch new hidden"]:
    texts = [p + c[:-1] for p, c in zip(prompts, continuations, strict=True)]
    ids, real = _pad_token_ids(texts, model.device)
    attn_mask = None if len(texts) == 1 else real.long()
    with torch.no_grad():
        hidden = model.model(ids, attention_mask=attn_mask, use_cache=False).last_hidden_state
        return _gather_continuation_hidden(hidden, [len(p) for p in prompts], continuations)


# Right-padded full prompt needs no explicit position_ids.
def teacher_continuation_hidden(
    model: CausalLM, prompts: Sequence[list[int]], continuations: Sequence[list[int]]
) -> list[BFloat16[Tensor, "_ hidden"]]:
    picked = _teacher_picked_hidden(model, prompts, continuations)
    return [picked[i, : len(c)].bfloat16().contiguous() for i, c in enumerate(continuations)]


# Loads only the frozen bf16 lm_head weight from a checkpoint (handles sharded and tied weights).
def load_lm_head(path: Path, device: torch.device) -> nn.Linear:
    index = path / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        key = "lm_head.weight" if "lm_head.weight" in weight_map else "model.embed_tokens.weight"
        shard = path / weight_map[key]
    else:
        shard = path / "model.safetensors"
        key = "lm_head.weight"
    with safe_open(shard, framework="pt", device=str(device)) as opened:
        available = set(opened.keys())
        if key not in available:
            key = "model.embed_tokens.weight"
        weight = opened.get_tensor(key).to(device=device, dtype=torch.bfloat16)
    head = nn.Linear(
        weight.shape[1], weight.shape[0], bias=False, device=device, dtype=weight.dtype
    )
    with torch.no_grad():
        head.weight.copy_(weight)
    head.requires_grad_(False)
    return head.eval()


# Each layer's key RMSNorm weight w, the scale RidgeMapper.key_scale puts mapped keys on.
def key_norm_weights(model: CausalLM) -> Float[Tensor, "layer dim"]:
    weights: list[Tensor] = []
    for layer in model.model.layers:
        norm = getattr(layer.self_attn, "k_norm", None)
        if not isinstance(norm, nn.Module):
            raise ValueError(f"{type(model).__name__} has no key norm to put mapped keys on")
        weights.append(cast(Tensor, norm.weight).detach().float())
    return torch.stack(weights)


def teacher_logprobs_from_hidden(
    model: CausalLM | nn.Linear, hiddens: Sequence[BFloat16[Tensor, "_ hidden"]]
) -> Float[Tensor, "batch new vocab"]:
    head = model if isinstance(model, nn.Linear) else model.lm_head
    device = head.weight.device
    longest = max(h.shape[0] for h in hiddens)
    padded = torch.stack([F.pad(h.to(device), (0, 0, 0, longest - h.shape[0])) for h in hiddens])
    with torch.no_grad():
        logits = _fp32_lm_head(head, padded)
    return F.log_softmax(logits, -1)


def teacher_logprobs(
    model: CausalLM, prompts: Sequence[list[int]], continuations: Sequence[list[int]]
) -> Float[Tensor, "batch new vocab"]:
    with torch.no_grad():
        logits = _fp32_lm_head(model.lm_head, _teacher_picked_hidden(model, prompts, continuations))
    return F.log_softmax(logits, -1)


# Minimal cache stub capturing one decoder layer's post-RoPE (keys, values) inside grad checkpoint.
class SingleLayerCache:
    def __init__(self) -> None:
        self.keys: Tensor | None = None
        self.values: Tensor | None = None

    def update(
        self, keys: Tensor, values: Tensor, layer_idx: int, cache_kwargs: Any = None
    ) -> tuple[Tensor, Tensor]:
        del layer_idx, cache_kwargs
        self.keys, self.values = keys, values
        return keys, values


# Differentiable source KV extraction with per-layer activation checkpointing (HF's built-in
# gradient_checkpointing disables use_cache=True, so we checkpoint each decoder layer directly).
def source_caches(
    model: CausalLM, prompts: Sequence[list[int]], *, checkpoint: bool = True
) -> list[SequenceKV]:
    device = model.device
    ids, real = _pad_token_ids(prompts, device)
    backbone = cast(Any, model.model)
    hidden: Tensor = backbone.embed_tokens(ids)
    position_ids = torch.arange(ids.shape[1], device=device).unsqueeze(0)
    raw_mask = None if len(prompts) == 1 else real.long()
    causal_mask = create_causal_mask(
        config=backbone.config,
        inputs_embeds=hidden,
        attention_mask=raw_mask,
        past_key_values=None,
        position_ids=position_ids,
    )
    cos, sin = backbone.rotary_emb(hidden, position_ids)
    use_ckpt = checkpoint and torch.is_grad_enabled()
    layer_keys: list[Tensor] = []
    layer_values: list[Tensor] = []

    def run_layer(
        decoder_layer: nn.Module,
        x: Tensor,
        mask: Tensor | None,
        pos_ids: Tensor,
        c: Tensor,
        s: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        slot = SingleLayerCache()
        out = decoder_layer(
            x,
            attention_mask=mask,
            position_ids=pos_ids,
            past_key_values=slot,
            use_cache=True,
            position_embeddings=(c, s),
        )
        assert slot.keys is not None
        assert slot.values is not None
        return out, slot.keys, slot.values

    def run_last_qwen3_kv(
        decoder_layer: Any, x: Tensor, c: Tensor, s: Tensor
    ) -> tuple[Tensor, Tensor]:
        # Only K and V are read from the final source layer; skip Q, attention, O, and MLP.
        from transformers.models.qwen3.modeling_qwen3 import rotate_half

        normed = decoder_layer.input_layernorm(x)
        attn = decoder_layer.self_attn
        k_proj = rearrange(
            attn.k_proj(normed), "batch token (head dim) -> batch token head dim", dim=attn.head_dim
        )
        k = rearrange(attn.k_norm(k_proj), "batch token head dim -> batch head token dim")
        v = rearrange(
            attn.v_proj(normed), "batch token (head dim) -> batch head token dim", dim=attn.head_dim
        )
        cos, sin = c.unsqueeze(1), s.unsqueeze(1)
        k = (k * cos) + (rotate_half(k) * sin)
        return k, v

    is_qwen3 = getattr(backbone.config, "model_type", None) in ("qwen3", "qwen3_moe")
    num_layers = len(backbone.layers)
    for layer_idx, decoder_layer in enumerate(backbone.layers):
        if layer_idx == num_layers - 1 and is_qwen3 and hasattr(decoder_layer.self_attn, "k_norm"):
            k, v = run_last_qwen3_kv(decoder_layer, hidden, cos, sin)
            layer_keys.append(k)
            layer_values.append(v)
            break
        if use_ckpt:
            # Checkpoint input must require grad when embeddings are frozen (attn-only).
            if not hidden.requires_grad:
                hidden = hidden.detach().requires_grad_(True)
            result = grad_checkpoint(
                run_layer,
                decoder_layer,
                hidden,
                causal_mask,
                position_ids,
                cos,
                sin,
                use_reentrant=False,
            )
            assert isinstance(result, tuple)
            hidden, k, v = result
        else:
            hidden, k, v = run_layer(decoder_layer, hidden, causal_mask, position_ids, cos, sin)
        layer_keys.append(k)
        layer_values.append(v)

    caches: list[SequenceKV] = []
    for row, length in enumerate(map(len, prompts)):
        keys = rearrange(
            torch.stack([k[row, :, :length] for k in layer_keys]),
            "layer head token dim -> layer token head dim",
        )
        values = rearrange(
            torch.stack([v[row, :, :length] for v in layer_values]),
            "layer head token dim -> layer token head dim",
        )
        caches.append(SequenceKV(keys, values))
    return caches


# Matches DenseModel.logits (bf16 matmul with fp32 output accumulation on CUDA) without casting
# the full frozen lm_head weight to fp32; PyTorch lacks autograd for mm(..., out_dtype=fp32).
class FrozenFp32Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, hidden: Tensor, weight: Tensor) -> Tensor:  # type: ignore[override]
        ctx.save_for_backward(weight)
        ctx.input_dtype = hidden.dtype
        ctx.batch = None if hidden.ndim == 2 else hidden.shape[0]
        flat = (
            hidden
            if hidden.ndim == 2
            else rearrange(hidden, "batch new hidden -> (batch new) hidden")
        )
        out = torch.mm(flat, weight.T, out_dtype=torch.float32)
        if ctx.batch is None:
            return out
        return rearrange(out, "(batch new) vocab -> batch new vocab", batch=ctx.batch)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor | None, None]:  # type: ignore[override]
        (weight,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None
        flat = (
            grad_output
            if ctx.batch is None
            else rearrange(grad_output, "batch new vocab -> (batch new) vocab")
        ).to(weight.dtype)
        grad_hidden = torch.mm(flat, weight).to(ctx.input_dtype)
        if ctx.batch is None:
            return grad_hidden, None
        return rearrange(
            grad_hidden, "(batch new) hidden -> batch new hidden", batch=ctx.batch
        ), None


def fp32_linear(
    hidden: Float[Tensor, "... in_dim"],
    weight: Float[Tensor, "out_dim in_dim"],
    bias: Float[Tensor, " out_dim"] | None = None,
) -> Float[Tensor, "... out_dim"]:
    if (
        hidden.device.type == "cuda"
        and hidden.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and bias is None
        and not (weight.requires_grad and torch.is_grad_enabled())
    ):
        out = FrozenFp32Matmul.apply(hidden, weight)
        assert isinstance(out, Tensor)
        return out
    return F.linear(hidden.float(), weight.float(), None if bias is None else bias.float())


def _fp32_lm_head(
    head: nn.Linear, hidden: Float[Tensor, "batch new hidden"]
) -> Float[Tensor, "batch new vocab"]:
    return fp32_linear(hidden, head.weight, cast(Tensor | None, head.bias))


def _length_mask(lengths: Sequence[int], device: torch.device) -> Bool[Tensor, "batch token"]:
    return torch.arange(max(lengths), device=device) < torch.tensor(lengths, device=device)[:, None]


def _pad_token_ids(
    rows: Sequence[list[int]], device: torch.device
) -> tuple[Int[Tensor, "batch token"], Bool[Tensor, "batch token"]]:
    longest = max(map(len, rows))
    ids = torch.tensor([row + [0] * (longest - len(row)) for row in rows], device=device)
    return ids, _length_mask([len(row) for row in rows], device)


# Gather predicting positions before lm_head to avoid vocab projection over the whole prompt.
def _gather_continuation_hidden(
    hidden: Float[Tensor, "batch token hidden"],
    before: Sequence[int],
    continuations: Sequence[list[int]],
) -> Float[Tensor, "batch new hidden"]:
    if min(before) < 1:
        raise ValueError("every row needs at least one token before its continuation")
    if not all(continuations):
        raise ValueError("every row needs a continuation")
    new = max(map(len, continuations))
    last = hidden.shape[1] - 1
    rows: list[list[int]] = []
    for start in before:
        rows.append([min(start - 1 + j, last) for j in range(new)])
    at = torch.tensor(rows, device=hidden.device)
    index = repeat(at, "batch new -> batch new hidden", hidden=hidden.shape[-1])
    return hidden.gather(1, index)
