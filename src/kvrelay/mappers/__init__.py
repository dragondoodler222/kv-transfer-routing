from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import torch
from jaxtyping import BFloat16, Float, Int
from torch import Tensor

from kvrelay.kvcache import SequenceKV
from kvrelay.models import ModelShape


# Lazy, layer-by-layer stream of mapped [token, head, dim] K/V with target RoPE applied.
# Streaming one layer at a time avoids materializing a full [layer, token, head, dim] SequenceKV
# in VRAM and lets target runners overlap mapping layer i+1 with attention on layer i.
@runtime_checkable
class MappedLayerStream(Protocol):
    def layer(
        self, layer: int
    ) -> tuple[BFloat16[Tensor, "token head dim"], BFloat16[Tensor, "token head dim"]]: ...


# Maps source positions `indices` to target `positions`. Must stay causal when indices==positions
# so prefix-cached pages remain shareable. Keep returned streams free of reference cycles.
# `ranges` marks sources whose indices are one contiguous span, which a mapper may slice instead of
# gathering. Mappers are free to ignore it.
@runtime_checkable
class KVMapper(Protocol):
    @property
    def shapes(self) -> tuple[ModelShape, ModelShape] | None: ...

    def prepare(
        self,
        sources: Sequence[SequenceKV],
        indices: Sequence[Int[Tensor, " _"]],
        positions: Sequence[Int[Tensor, " _"]],
        *,
        ranges: Sequence[tuple[int, int] | None] | None = None,
    ) -> MappedLayerStream: ...


# Pass-through mapper for same-model checks that assumes indices == positions without GPU sync.
class IdentityMapper:
    @property
    def shapes(self) -> None:
        return None

    def prepare(
        self,
        sources: Sequence[SequenceKV],
        indices: Sequence[Int[Tensor, " _"]],
        positions: Sequence[Int[Tensor, " _"]],
        *,
        ranges: Sequence[tuple[int, int] | None] | None = None,
    ) -> MappedLayerStream:
        keys = gather_kv_positions(
            [source.keys for source in sources],
            indices,
            dtype=torch.bfloat16,
            copy=False,
            ranges=ranges,
        )
        values = gather_kv_positions(
            [source.values for source in sources],
            indices,
            dtype=torch.bfloat16,
            copy=False,
            ranges=ranges,
        )
        return MappedLayerTensors(keys, values)


# Avoids copying a lone tensor (torch.cat would copy it).
def join(tensors: Sequence[Tensor], dim: int = 0) -> Tensor:
    if not tensors:
        raise ValueError("nothing to join")
    return tensors[0] if len(tensors) == 1 else torch.cat(list(tensors), dim=dim)


# Gathers selected token positions from one or more layer-major [layer, token, head, dim] caches.
# Pre-allocates output so peak memory is result + one source slice, not 2x all slices.
def gather_kv_positions(
    caches: Sequence[Float[Tensor, "layer _ head dim"]],
    indices: Sequence[Int[Tensor, " _"]],
    dtype: torch.dtype | None = None,
    *,
    copy: bool = True,
    ranges: Sequence[tuple[int, int] | None] | None = None,
) -> Float[Tensor, "layer token head dim"]:
    if len(caches) != len(indices):
        raise ValueError(f"{len(caches)} caches but {len(indices)} index tensors")
    if not caches:
        raise ValueError("nothing to gather")
    if ranges is not None and len(ranges) != len(caches):
        raise ValueError(f"{len(ranges)} ranges for {len(caches)} caches")
    if ranges is not None:
        for cache, index, span in zip(caches, indices, ranges, strict=True):
            if span is None:
                continue
            lo, hi = span
            if lo < 0 or hi < lo or hi > cache.shape[1] or hi - lo != len(index):
                raise ValueError(
                    f"range {span} does not match {len(index)} indices in cache of length"
                    f" {cache.shape[1]}"
                )
    first = caches[0]
    target_dtype = first.dtype if dtype is None else dtype
    if any(cache.requires_grad for cache in caches):
        parts: list[Tensor] = []
        for i, (cache, index) in enumerate(zip(caches, indices, strict=True)):
            span = None if ranges is None else ranges[i]
            picked = cache[:, span[0] : span[1]] if span is not None else cache[:, index]
            parts.append(picked.to(target_dtype))
        result = join(parts, dim=1)
        if (
            copy
            and len(caches) == 1
            and result.untyped_storage().data_ptr() == first.untyped_storage().data_ptr()
        ):
            return result.clone()
        return result
    if len(caches) == 1 and ranges is not None and ranges[0] is not None:
        lo, hi = ranges[0]
        sliced = first[:, lo:hi]
        if sliced.dtype == target_dtype:
            return sliced.clone() if copy else sliced
        return sliced.to(target_dtype)
    layers, _, heads, dim = first.shape
    total = sum(len(index) for index in indices)
    gathered = first.new_empty((layers, total, heads, dim), dtype=target_dtype)
    start = 0
    for i, (cache, index) in enumerate(zip(caches, indices, strict=True)):
        end = start + len(index)
        part = gathered[:, start:end]
        span = None if ranges is None else ranges[i]
        if span is not None:
            part.copy_(cache[:, span[0] : span[1]])
        elif cache.dtype == target_dtype:
            torch.index_select(cache, 1, index, out=part)
        else:
            part.copy_(cache[:, index])
        start = end
    return gathered


class MappedLayerTensors:
    def __init__(
        self,
        keys: BFloat16[Tensor, "layer token head dim"],
        values: BFloat16[Tensor, "layer token head dim"],
    ) -> None:
        self.keys, self.values = keys, values

    def layer(
        self, layer: int
    ) -> tuple[BFloat16[Tensor, "token head dim"], BFloat16[Tensor, "token head dim"]]:
        return self.keys[layer], self.values[layer]


# Upper bound on RidgeMapper.prepare + CudaRidgeLayers peak temporaries:
# 1.0x gathered source K/V + 0.5x headroom for k-layer feature scratch and paired layer outputs.
# Target memory budgets in engine/dense/memory.py depend on this bound.
def mapping_scratch_bytes(source: ModelShape, tokens: int) -> int:
    return tokens * source.kv_bytes_per_token * 3 // 2
