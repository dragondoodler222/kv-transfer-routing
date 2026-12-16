# Runtime linear KV mapper: stores fitted weights, saves/loads safetensors, and projects
# source KV caches into target layers (see ridge_fit.py for offline Ridge / Recolor fitting).

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import cast

import msgspec
import torch
from einops import rearrange
from jaxtyping import BFloat16, Float, Int
from safetensors.torch import load_file, save_file  # pyright: ignore[reportUnknownVariableType]
from torch import Tensor

from kvrelay.files import safetensors_metadata, write_atomically
from kvrelay.kvcache import RoPE, Rotation, SequenceKV
from kvrelay.mappers import MappedLayerStream, gather_kv_positions, join
from kvrelay.models import ModelShape

# Share of a layer's median |w| below which a key-norm weight is excluded from mapped-key RMS.
KEY_SCALE_FLOOR = 0.1


# Precompute s = 1 / (w * sqrt(|kept|)) on kept dims (0 elsewhere) so rms(k / w)^2 = sum((k * s)^2).
def _inv_key_scale(scale: Float[Tensor, "tgt_layer dim"]) -> Float[Tensor, "tgt_layer dim"]:
    w = scale.float()
    med = w.abs().median(dim=-1, keepdim=True).values
    kept = (w.abs() >= KEY_SCALE_FLOOR * med) & (w != 0)
    safe_w = torch.where(kept, w, 1.0)
    count = kept.sum(dim=-1, keepdim=True).float().clamp(min=1.0)
    return torch.where(kept, torch.rsqrt(count) / safe_w, 0.0).contiguous()


def apply_inv_key_scale(
    keys: Float[Tensor, "... head dim"],
    inv_scale: Float[Tensor, " dim"],
    rms_eps: float,
) -> Float[Tensor, "... head dim"]:
    scaled = keys.float() * inv_scale
    return keys * torch.rsqrt((scaled * scaled).sum(-1, keepdim=True) + rms_eps)


def _scale_keys_inplace_cuda(
    keys: BFloat16[Tensor, "c token head dim"],
    inv_scale: Float[Tensor, "c dim"],
    rms_eps: float,
) -> None:
    from kvrelay.mappers.key_norm import scale_keys_inplace_cuda

    scale_keys_inplace_cuda(keys, inv_scale, rms_eps)


# FlashInfer rotates two tensors per launch: pair layers, or split heads on a trailing odd layer.
def _rotate_layers_inplace_cuda(
    keys: BFloat16[Tensor, "layer token head dim"],
    positions: Int[Tensor, " token"],
    rope: RoPE,
) -> None:
    count = keys.shape[0]
    for i in range(0, count - 1, 2):
        rope.apply_pair_inplace(keys[i], keys[i + 1], positions)
    if count % 2 == 1:
        last = keys[count - 1]
        half = last.shape[1] // 2
        rope.apply_pair_inplace(last[:, :half], last[:, half:], positions)


@dataclass(frozen=True, eq=False)
class RidgeMapper:
    source: ModelShape
    target: ModelShape
    selected: Int[Tensor, "tgt_layer k"]
    key_weight: Float[Tensor, "tgt_layer feature tgt_width"]
    key_bias: Float[Tensor, "tgt_layer tgt_width"]
    value_weight: Float[Tensor, "tgt_layer feature tgt_width"]
    value_bias: Float[Tensor, "tgt_layer tgt_width"]
    key_scale: Float[Tensor, "tgt_layer dim"] | None = None

    def to(self, device: torch.device, weight_dtype: torch.dtype) -> "RidgeMapper":
        layers, features, width = self.key_weight.shape
        packed = torch.empty((layers, 2, width, features), dtype=weight_dtype, device=device)
        packed[:, 0].copy_(rearrange(self.key_weight, "l f w -> l w f"))
        packed[:, 1].copy_(rearrange(self.value_weight, "l f w -> l w f"))
        packed_bias = torch.empty((layers, 2, width), dtype=self.key_bias.dtype, device=device)
        packed_bias[:, 0].copy_(self.key_bias)
        packed_bias[:, 1].copy_(self.value_bias)
        moved = replace(
            self,
            selected=self.selected.to(device),
            key_weight=rearrange(packed[:, 0], "l w f -> l f w"),
            key_bias=packed_bias[:, 0],
            value_weight=rearrange(packed[:, 1], "l w f -> l f w"),
            value_bias=packed_bias[:, 1],
            key_scale=None if self.key_scale is None else self.key_scale.to(device, torch.float32),
        )
        kv_bias = packed_bias if packed_bias.dtype == weight_dtype else packed_bias.to(weight_dtype)
        moved.__dict__["chosen"] = self.chosen
        moved.__dict__["kv_packed"] = (packed, kv_bias)
        moved.__dict__["inv_key_scale"] = (
            None if moved.key_scale is None else _inv_key_scale(moved.key_scale)
        )
        return moved

    @cached_property
    def inv_key_scale(self) -> Float[Tensor, "tgt_layer dim"] | None:
        return None if self.key_scale is None else _inv_key_scale(self.key_scale)

    @property
    def shapes(self) -> tuple[ModelShape, ModelShape]:
        return self.source, self.target

    @cached_property
    def chosen(self) -> list[list[int]]:
        return cast(list[list[int]], self.selected.tolist())  # pyright: ignore[reportUnknownMemberType]

    @cached_property
    def kv_packed(
        self,
    ) -> tuple[
        Float[Tensor, "tgt_layer 2 tgt_width feature"],
        Float[Tensor, "tgt_layer 2 tgt_width"],
    ]:
        packed = torch.stack(
            [
                rearrange(self.key_weight, "l f w -> l w f"),
                rearrange(self.value_weight, "l f w -> l w f"),
            ],
            dim=1,
        ).contiguous()
        packed_bias = (
            torch.stack([self.key_bias, self.value_bias], dim=1)
            .to(self.key_weight.dtype)
            .contiguous()
        )
        return packed, packed_bias

    def _validate_prepare(
        self,
        sources: Sequence[SequenceKV],
        indices: Sequence[Int[Tensor, " _"]],
        positions: Sequence[Int[Tensor, " _"]],
    ) -> bool:
        if not sources:
            raise ValueError("a step maps at least one source")
        if not len(sources) == len(indices) == len(positions):
            raise ValueError(
                f"{len(sources)} sources, {len(indices)} index tensors and {len(positions)}"
                " position tensors"
            )
        for index, position in zip(indices, positions, strict=True):
            if len(index) != len(position):
                raise ValueError(f"{len(index)} source indices for {len(position)} positions")
        shape = self.source
        expected = (shape.layers, shape.kv_heads, shape.head_dim)
        for source in sources:
            layers, _, heads, dim = source.keys.shape
            if (layers, heads, dim) != expected:
                raise ValueError(f"source cache has shape {source.keys.shape}, expected {expected}")
        return not shape.rotary and all(source.keys is source.values for source in sources)

    def _prepare_source_kv(
        self,
        sources: Sequence[SequenceKV],
        indices: Sequence[Int[Tensor, " _"]],
        positions: Sequence[Int[Tensor, " _"]],
        *,
        ranges: Sequence[tuple[int, int] | None] | None,
        cuda_inplace: bool,
    ) -> tuple[
        Float[Tensor, "layer token head dim"],
        Float[Tensor, "layer token head dim"],
        Int[Tensor, " token"],
    ]:
        shared = self._validate_prepare(sources, indices, positions)
        shape, dtype = self.source, self.key_weight.dtype
        keys = gather_kv_positions(
            [s.keys for s in sources], indices, dtype, copy=shape.rotary, ranges=ranges
        )
        if shape.rotary and keys.shape[1] > 0:
            at = join(indices)
            if cuda_inplace and shape.kv_heads % 2 == 0 and shape.head_dim in (64, 128, 256):
                # Negated int32 positions make FlashInfer apply inverse RoPE in place.
                _rotate_layers_inplace_cuda(
                    keys, -at.to(device=keys.device, dtype=torch.int32), shape.rope
                )
            else:
                rotation = shape.rope.at(at, shape.head_dim, keys.device)
                if keys.requires_grad:
                    keys = torch.stack(
                        [rotation.invert(keys[layer]).to(dtype) for layer in range(shape.layers)],
                        dim=0,
                    )
                else:
                    for layer in range(shape.layers):
                        keys[layer] = rotation.invert(keys[layer])
        values = (
            keys
            if shared
            else gather_kv_positions(
                [s.values for s in sources], indices, dtype, copy=False, ranges=ranges
            )
        )
        return keys, values, join(positions)

    def prepare_linear(
        self,
        sources: Sequence[SequenceKV],
        indices: Sequence[Int[Tensor, " _"]],
        positions: Sequence[Int[Tensor, " _"]],
        *,
        ranges: Sequence[tuple[int, int] | None] | None = None,
    ) -> "RidgeLayers":
        keys, values, joined_positions = self._prepare_source_kv(
            sources, indices, positions, ranges=ranges, cuda_inplace=False
        )
        return RidgeLayers(self, keys, values, joined_positions)

    def prepare(
        self,
        sources: Sequence[SequenceKV],
        indices: Sequence[Int[Tensor, " _"]],
        positions: Sequence[Int[Tensor, " _"]],
        *,
        ranges: Sequence[tuple[int, int] | None] | None = None,
    ) -> MappedLayerStream:
        target = self.target
        if (
            self.key_weight.is_cuda
            and not self.key_weight.requires_grad
            and not any(
                source.keys.requires_grad or source.values.requires_grad for source in sources
            )
            and all(source.keys.device == self.key_weight.device for source in sources)
            and self.key_weight.dtype == torch.bfloat16
            and target.kv_heads % 2 == 0
            and target.head_dim in (64, 128, 256)
        ):
            keys, values, joined_positions = self._prepare_source_kv(
                sources, indices, positions, ranges=ranges, cuda_inplace=True
            )
            return CudaRidgeLayers(self, keys, values, joined_positions)
        return self.prepare_linear(sources, indices, positions, ranges=ranges)

    def save(self, path: Path, metadata: Mapping[str, str] | None = None) -> None:
        tensors = {
            "selected": self.selected.long(),
            "key_weight": self.key_weight.float(),
            "key_bias": self.key_bias.float(),
            "value_weight": self.value_weight.float(),
            "value_bias": self.value_bias.float(),
        }
        if self.key_scale is not None:
            tensors["key_scale"] = self.key_scale.float()
        saved = dict(metadata or {}) | {
            "source": msgspec.json.encode(self.source).decode(),
            "target": msgspec.json.encode(self.target).decode(),
        }
        tensors = {name: t.contiguous().cpu() for name, t in tensors.items()}
        write_atomically(path, lambda partial: save_file(tensors, partial, saved))

    @staticmethod
    def load(path: Path) -> "RidgeMapper":
        metadata = safetensors_metadata(path)
        tensors: dict[str, Tensor] = load_file(path)
        mapper = RidgeMapper(
            msgspec.json.decode(metadata["source"], type=ModelShape),
            msgspec.json.decode(metadata["target"], type=ModelShape),
            tensors["selected"],
            tensors["key_weight"],
            tensors["key_bias"],
            tensors["value_weight"],
            tensors["value_bias"],
            tensors.get("key_scale"),
        )
        mapper.check()
        return mapper

    def check(self) -> None:
        source, target = self.source, self.target
        if self.selected.ndim != 2:
            raise ValueError(f"selected has {self.selected.ndim} dimensions, expected 2")
        layers, k = self.selected.shape
        if k < 1:
            raise ValueError(f"each target layer must read at least one source layer, got k={k}")
        width = target.kv_heads * target.head_dim
        weight = (target.layers, k * source.kv_heads * source.head_dim, width)
        bias = (target.layers, width)
        for name, tensor, expected in (
            ("selected", self.selected, (target.layers, k)),
            ("key_weight", self.key_weight, weight),
            ("key_bias", self.key_bias, bias),
            ("value_weight", self.value_weight, weight),
            ("value_bias", self.value_bias, bias),
        ):
            if tuple(tensor.shape) != expected:
                raise ValueError(f"{name} is {tuple(tensor.shape)}, expected {expected}")
        if self.key_scale is not None:
            if tuple(self.key_scale.shape) != (target.layers, target.head_dim):
                raise ValueError(
                    f"key_scale is {tuple(self.key_scale.shape)}, expected "
                    f"{(target.layers, target.head_dim)}"
                )
            if not bool(torch.isfinite(self.key_scale).all()):
                raise ValueError("key_scale has non-finite values")
        if self.selected.dtype != torch.int64:
            raise ValueError(f"selected is {self.selected.dtype}, expected int64")
        if layers and not 0 <= int(self.selected.min()) <= int(self.selected.max()) < source.layers:
            raise ValueError(f"selected source layers must be in [0, {source.layers})")


# General (CPU / fp32 / autograd-safe) linear layer stream; also used by LowRankResidual.
class RidgeLayers:
    def __init__(
        self,
        mapper: RidgeMapper,
        keys: Float[Tensor, "layer token head dim"],
        values: Float[Tensor, "layer token head dim"],
        positions: Int[Tensor, " token"],
    ) -> None:
        self.mapper = mapper
        self.keys = keys
        self.values = values
        self._positions = positions

    @cached_property
    def rotation(self) -> Rotation:
        target = self.mapper.target
        return target.rope.at(self._positions, target.head_dim, self.keys.device)

    def layer(
        self, layer: int
    ) -> tuple[BFloat16[Tensor, "token head dim"], BFloat16[Tensor, "token head dim"]]:
        keys, values = self.linear(layer)
        return self.finish(keys, values, layer)

    def linear(
        self, layer: int
    ) -> tuple[Float[Tensor, "token tgt_width"], Float[Tensor, "token tgt_width"]]:
        mapper = self.mapper
        chosen = mapper.chosen[layer]
        x = _gather_chosen_layers(self.keys, chosen)
        keys = (x @ mapper.key_weight[layer]).float() + mapper.key_bias[layer]
        if self.values is not self.keys:
            del x
            x = _gather_chosen_layers(self.values, chosen)
        values = (x @ mapper.value_weight[layer]).float() + mapper.value_bias[layer]
        return keys, values

    def finish(
        self,
        keys: Float[Tensor, "token tgt_width"],
        values: Float[Tensor, "token tgt_width"],
        layer: int | None = None,
    ) -> tuple[BFloat16[Tensor, "token head dim"], BFloat16[Tensor, "token head dim"]]:
        by_head = "token (head dim) -> token head dim"
        heads = {"head": self.mapper.target.kv_heads}
        keys_by_head = rearrange(keys, by_head, **heads)
        if (inv_scale := self.mapper.inv_key_scale) is not None:
            if layer is None:
                raise ValueError("layer is required when applying key_scale")
            keys_by_head = apply_inv_key_scale(
                keys_by_head, inv_scale[layer], self.mapper.target.rms_eps
            )
        return self.rotation.apply(keys_by_head).bfloat16(), rearrange(
            values, by_head, **heads
        ).bfloat16()


# CUDA bf16 inference: computes target layers in pairs so FlashInfer rotates two per launch.
class CudaRidgeLayers:
    def __init__(
        self,
        mapper: RidgeMapper,
        keys: BFloat16[Tensor, "layer token head dim"],
        values: BFloat16[Tensor, "layer token head dim"],
        positions: Int[Tensor, " token"],
    ) -> None:
        self.mapper, self.keys, self.values, self._positions = mapper, keys, values, positions
        self._keys_2d = rearrange(keys, "layer token head dim -> layer token (head dim)")
        self._values_2d = (
            self._keys_2d
            if values is keys
            else rearrange(values, "layer token head dim -> layer token (head dim)")
        )
        self._weight, self._bias = mapper.kv_packed
        self._k = mapper.selected.shape[1]
        tokens, source_width = self._keys_2d.shape[1], self._keys_2d.shape[2]
        self._scratch: Tensor | None = (
            self._keys_2d.new_empty((tokens, self._k * source_width))
            if self._k > 1 and tokens > 0
            else None
        )
        self._pair_start = self._pair_end = 0
        self._pair_keys: Tensor | None = None
        self._pair_values: Tensor | None = None

    @cached_property
    def _positions_i32(self) -> Int[Tensor, " token"]:
        return self._positions.to(device=self.keys.device, dtype=torch.int32)

    def layer(
        self, layer: int
    ) -> tuple[BFloat16[Tensor, "token head dim"], BFloat16[Tensor, "token head dim"]]:
        target = self.mapper.target
        if not 0 <= layer < target.layers:
            raise IndexError(f"target layer {layer} is outside [0, {target.layers})")
        tokens = self._keys_2d.shape[1]
        if tokens == 0:
            empty = self._keys_2d.new_empty((0, target.kv_heads, target.head_dim))
            return empty, empty
        if not (self._pair_start <= layer < self._pair_end):
            self._pair_keys = self._pair_values = None
            start, end = layer, min(layer + 2, target.layers)
            count = end - start
            target_width = target.kv_heads * target.head_dim
            mapped_keys = self._keys_2d.new_empty((count, tokens, target_width))
            mapped_values = self._keys_2d.new_empty((count, tokens, target_width))
            if self._values_2d is self._keys_2d:
                prev_chosen: list[int] | None = None
                features: Tensor | None = None
                for offset, target_layer in enumerate(range(start, end)):
                    chosen = self.mapper.chosen[target_layer]
                    if self._k == 1:
                        features = self._keys_2d[chosen[0]]
                    elif chosen != prev_chosen:
                        assert self._scratch is not None
                        torch.cat([self._keys_2d[s] for s in chosen], dim=1, out=self._scratch)
                        features, prev_chosen = self._scratch, chosen
                    assert features is not None
                    for kind, mapped in ((0, mapped_keys), (1, mapped_values)):
                        torch.addmm(
                            self._bias[target_layer, kind],
                            features,
                            self._weight[target_layer, kind].T,
                            out=mapped[offset],
                        )
            else:
                for kind, source_2d, mapped in (
                    (0, self._keys_2d, mapped_keys),
                    (1, self._values_2d, mapped_values),
                ):
                    prev_chosen = None
                    features = None
                    for offset, target_layer in enumerate(range(start, end)):
                        chosen = self.mapper.chosen[target_layer]
                        if self._k == 1:
                            features = source_2d[chosen[0]]
                        elif chosen != prev_chosen:
                            assert self._scratch is not None
                            torch.cat([source_2d[s] for s in chosen], dim=1, out=self._scratch)
                            features, prev_chosen = self._scratch, chosen
                        assert features is not None
                        torch.addmm(
                            self._bias[target_layer, kind],
                            features,
                            self._weight[target_layer, kind].T,
                            out=mapped[offset],
                        )
            keys_by_head = rearrange(
                mapped_keys, "c token (head dim) -> c token head dim", head=target.kv_heads
            )
            values_by_head = rearrange(
                mapped_values, "c token (head dim) -> c token head dim", head=target.kv_heads
            )
            if (inv_scale := self.mapper.inv_key_scale) is not None:
                _scale_keys_inplace_cuda(keys_by_head, inv_scale[start:end], target.rms_eps)
            _rotate_layers_inplace_cuda(keys_by_head, self._positions_i32, target.rope)
            self._pair_keys, self._pair_values = keys_by_head, values_by_head
            self._pair_start, self._pair_end = start, end
        assert self._pair_keys is not None
        assert self._pair_values is not None
        offset = layer - self._pair_start
        return self._pair_keys[offset], self._pair_values[offset]


def _gather_chosen_layers(
    cache: Float[Tensor, "layer token head dim"],
    chosen: list[int],
) -> Float[Tensor, "token feature"]:
    if len(chosen) == 1:
        return rearrange(cache[chosen[0]], "token head dim -> token (head dim)")
    return torch.cat(
        [rearrange(cache[s], "token head dim -> token (head dim)") for s in chosen],
        dim=-1,
    )
