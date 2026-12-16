# Trainable low-rank update W = W0 + down @ up (fp32, pre-RoPE) that folds into RidgeMapper.

from collections.abc import Sequence
from dataclasses import replace

import torch
from einops import rearrange
from jaxtyping import BFloat16, Float, Int
from torch import Tensor, nn

from kvrelay.kvcache import SequenceKV
from kvrelay.mappers import MappedLayerStream
from kvrelay.mappers.ridge import RidgeLayers, RidgeMapper
from kvrelay.models import ModelShape


# `base` is not an nn.Module so only `down` and `up` (zero-init) train and appear in state_dict.
# Construct on the training device: Module.to() would not move `base`.
class LowRankResidual(nn.Module):
    def __init__(
        self, base: RidgeMapper, rank: int, seed: int = 0, *, train_bias: bool = False
    ) -> None:
        if rank < 1:
            raise ValueError(f"rank must be positive, got {rank}")
        super().__init__()
        self.base = base
        layers, features, width = base.key_weight.shape
        device = base.key_weight.device
        generator = torch.Generator(device=device).manual_seed(seed)
        down = torch.randn(2, layers, features, rank, generator=generator, device=device)
        self.down = nn.Parameter(down / features**0.5)
        self.up = nn.Parameter(torch.zeros(2, layers, rank, width, device=device))
        self.bias: nn.Parameter | None = (
            nn.Parameter(torch.zeros(2, layers, width, device=device)) if train_bias else None
        )
        # Cached host ints avoid per-step GPU syncs when indexing `selected`.
        self.chosen = base.chosen

    @property
    def shapes(self) -> tuple[ModelShape, ModelShape]:
        return self.base.shapes

    def prepare(
        self,
        sources: Sequence[SequenceKV],
        indices: Sequence[Int[Tensor, " _"]],
        positions: Sequence[Int[Tensor, " _"]],
        *,
        ranges: Sequence[tuple[int, int] | None] | None = None,
    ) -> MappedLayerStream:
        if self.down.device != self.base.key_weight.device:
            raise ValueError(
                f"factors on {self.down.device}, base on {self.base.key_weight.device}"
            )
        base = self.base.prepare_linear(sources, indices, positions, ranges=ranges)
        return ResidualLayers(base, self.down, self.up, self.bias, self.chosen)

    def fold_into_ridge(self, target_base: RidgeMapper | None = None) -> RidgeMapper:
        base = self.base if target_base is None else target_base
        device = base.key_weight.device
        with torch.no_grad():
            update = (self.down @ self.up).to(device)
            key_bias = base.key_bias
            value_bias = base.value_bias
            if self.bias is not None:
                bias = self.bias.to(device)
                key_bias = key_bias + bias[0].to(key_bias.dtype)
                value_bias = value_bias + bias[1].to(value_bias.dtype)
        return replace(
            base,
            key_weight=base.key_weight + update[0].to(base.key_weight.dtype),
            key_bias=key_bias,
            value_weight=base.value_weight + update[1].to(base.value_weight.dtype),
            value_bias=value_bias,
        )


# Hooks between RidgeLayers.linear() and RidgeLayers.finish() so the low-rank update is added
# pre-key-norm and pre-RoPE, matching fold_into_ridge() exactly.
class ResidualLayers:
    def __init__(
        self,
        base: RidgeLayers,
        down: Float[Tensor, "2 layer feature rank"],
        up: Float[Tensor, "2 layer rank width"],
        bias: Float[Tensor, "2 layer width"] | None,
        chosen: list[list[int]],
    ) -> None:
        self.base, self.down, self.up, self.bias, self.chosen = base, down, up, bias, chosen

    def layer(
        self, layer: int
    ) -> tuple[BFloat16[Tensor, "token head dim"], BFloat16[Tensor, "token head dim"]]:
        base, down, up, bias = self.base, self.down, self.up, self.bias
        chosen = self.chosen[layer]
        keys, values = base.linear(layer)
        keys = keys + _low_rank_project(base.keys, down[0, layer], chosen) @ up[0, layer]
        values = values + _low_rank_project(base.values, down[1, layer], chosen) @ up[1, layer]
        if bias is not None:
            keys = keys + bias[0, layer]
            values = values + bias[1, layer]
        return base.finish(keys, values, layer)


# Sums per-layer views instead of concatenating features so autograd does not retain a gathered
# copy per target layer. Multiplies in `cache.dtype` (no fp32 copy per layer when bf16).
def _low_rank_project(
    cache: Float[Tensor, "layer token head dim"],
    down: Float[Tensor, "feature rank"],
    chosen: list[int],
) -> Float[Tensor, "token rank"]:
    blocks = rearrange(down, "(k feature) rank -> k feature rank", k=len(chosen))
    total: Tensor | None = None
    for source, block in zip(chosen, blocks, strict=True):
        features = rearrange(cache[source], "token head dim -> token (head dim)")
        product = (features @ block.to(features.dtype)).float()
        total = product if total is None else total + product
    assert total is not None
    return total
