# Core KV cache containers (SequenceKV, CarriedKV) and rotary position embedding math (RoPE).

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch
from einops import rearrange
from jaxtyping import Float, Int
from torch import Tensor


@runtime_checkable
class CarriedKV(Protocol):
    @property
    def tokens(self) -> int: ...

    @property
    def kv_shape(self) -> tuple[int, int, int]: ...

    def load(self, device: torch.device) -> "SequenceKV": ...


# Layer-major `[layer, token, head, dim]` dense/GQA KV cache with RoPE from position 0
# (or non-rotary source features with `head=1` and `values is keys`; MLA caches live outside core).
#
# Identity hashing (`eq=False`) + `weakref_slot=True` are required for VRAM safety: runners and
# mappers cache derived GPU copies in a `WeakKeyDictionary[SequenceKV, SequenceKV]` across batched
# injection steps so copies auto-evict the instant the relay drops its last reference to the source.
@dataclass(frozen=True, slots=True, weakref_slot=True, eq=False)
class SequenceKV:
    keys: Float[Tensor, "layer token head dim"]
    values: Float[Tensor, "layer token head dim"]

    def __post_init__(self) -> None:
        keys, values = self.keys, self.values
        if keys.ndim != 4 or keys.shape != values.shape:
            raise ValueError(f"keys {keys.shape} and values {values.shape}")
        if keys.dtype != values.dtype or keys.device != values.device:
            raise ValueError(
                f"keys are {keys.dtype} on {keys.device}, values {values.dtype} on {values.device}"
            )

    @classmethod
    def from_features(cls, features: Float[Tensor, "layer token head dim"]) -> "SequenceKV":
        return cls(features, features)

    @property
    def tokens(self) -> int:
        return self.keys.shape[1]

    @property
    def kv_shape(self) -> tuple[int, int, int]:
        return (self.keys.shape[0], self.keys.shape[2], self.keys.shape[3])

    @property
    def nbytes(self) -> int:
        base = self.keys.numel() * self.keys.element_size()
        return base if self.values is self.keys else 2 * base

    def load(self, device: torch.device) -> "SequenceKV":
        keys = self.keys.to(device)
        values = keys if self.values is self.keys else self.values.to(device)
        if keys is self.keys and values is self.values:
            return self
        return SequenceKV(keys, values)


@dataclass(frozen=True, slots=True)
class RoPE:
    theta: float

    def frequencies(self, dim: int, device: torch.device) -> Float[Tensor, " half"]:
        return 1.0 / self.theta ** (torch.arange(0, dim, 2, device=device).float() / dim)

    def at(self, positions: Int[Tensor, " token"], dim: int, device: torch.device) -> "Rotation":
        angles = positions.to(device).float()[:, None] * self.frequencies(dim, device)
        cos = rearrange(angles.cos().repeat(1, 2), "token dim -> token 1 dim")
        sin = rearrange(angles.sin().repeat(1, 2), "token dim -> token 1 dim")
        return Rotation(cos, sin)

    def invert(
        self, keys: Float[Tensor, "token head dim"], positions: Int[Tensor, " token"]
    ) -> Float[Tensor, "token head dim"]:
        return self.at(positions, keys.shape[-1], keys.device).invert(keys)

    # CUDA-only in-place FlashInfer RoPE on a pair `(a, b)` (e.g. `(q, k)` or two key layers).
    def apply_pair_inplace(
        self,
        a: Float[Tensor, "token a_head dim"],
        b: Float[Tensor, "token b_head dim"],
        positions: Int[Tensor, " token"],
    ) -> None:
        from flashinfer.rope import apply_rope_pos_ids_inplace

        apply_rope_pos_ids_inplace(a, b, positions, rope_theta=self.theta)


# Precomputed fp32 cos/sin reused across layers, kept alongside FlashInfer because mappers need
# inverse RoPE (`invert`), CPU execution during fitting/tests, and out-of-place fp32 for autograd.
@dataclass(frozen=True, slots=True)
class Rotation:
    cos: Float[Tensor, "token 1 dim"]
    sin: Float[Tensor, "token 1 dim"]

    def apply(self, keys: Float[Tensor, "token head dim"]) -> Float[Tensor, "token head dim"]:
        x, turned = self._parts(keys)
        return x * self.cos + turned

    def invert(self, keys: Float[Tensor, "token head dim"]) -> Float[Tensor, "token head dim"]:
        x, turned = self._parts(keys)
        return x * self.cos - turned

    def _parts(
        self, keys: Float[Tensor, "token head dim"]
    ) -> tuple[Float[Tensor, "token head dim"], Float[Tensor, "token head dim"]]:
        x = keys.float()
        first, second = x.chunk(2, dim=-1)
        return x, torch.cat([-second, first], dim=-1) * self.sin
