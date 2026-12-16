# Disk cache of precomputed teacher final hidden states (and optional intermediate layer taps).
# Running a large frozen teacher (e.g. 32B) on every training epoch is slow and takes GPU memory.
# Instead, we run the teacher once, pack every prompt's active-position hidden vectors end-to-end
# into one flat `[total_tokens, hidden_dim]` safetensors tensor plus an `offsets` index, and
# memory-map it during training so each batch reads only its slices without loading the full file
# into RAM.

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import torch
from jaxtyping import Float
from safetensors import safe_open
from safetensors.torch import (
    save_file,  # pyright: ignore[reportUnknownVariableType]
)
from torch import Tensor

from kvrelay.files import write_atomically


def _build_ranges(
    keys: Sequence[str], offsets: Sequence[int], total_rows: int
) -> dict[str, tuple[int, int]]:
    if len(offsets) != len(keys) + 1:
        raise ValueError(
            f"expected {len(keys) + 1} offsets for {len(keys)} keys, got {len(offsets)}"
        )
    ranges: dict[str, tuple[int, int]] = {}
    for i, key in enumerate(keys):
        start, end = int(offsets[i]), int(offsets[i + 1])
        if start < 0 or end < start or end > total_rows:
            raise ValueError(
                f"teacher cache offset [{start}, {end}) for key {key!r} "
                f"is outside [0, {total_rows}]"
            )
        if key in ranges:
            raise ValueError(f"duplicate teacher cache key {key!r}")
        ranges[key] = (start, end)
    return ranges


class TeacherCache:
    def __init__(
        self,
        handle: Any,
        hiddens: Any,
        taps: dict[int, Any],
        ranges: dict[str, tuple[int, int]],
        hidden_dim: int,
        dtype: torch.dtype,
        metadata: dict[str, str],
    ) -> None:
        self._handle = handle
        self._hiddens = hiddens
        self._taps = taps
        self._ranges = ranges
        self._hidden_dim = hidden_dim
        self._dtype = dtype
        self.metadata = metadata

    def __len__(self) -> int:
        return len(self._ranges)

    @classmethod
    def open(cls, path: Path, *, tap_layers: Sequence[int] = ()) -> "TeacherCache":
        handle = cast(Any, safe_open(path, framework="pt"))
        meta = cast(dict[str, str], handle.metadata() or {})
        if "keys" not in meta:
            raise ValueError(f"{path} is not a single-file TeacherCache (missing 'keys' metadata)")
        keys = cast(list[str], json.loads(meta["keys"]))
        offsets = cast(list[int], handle.get_tensor("offsets").tolist())
        h_slice = handle.get_slice("hiddens")
        shape = cast(list[int], h_slice.get_shape())
        ranges = _build_ranges(keys, offsets, int(shape[0]))
        t_slices = {idx: handle.get_slice(f"tap_{idx}") for idx in tap_layers}
        for idx, sl in t_slices.items():
            t_shape = cast(list[int], sl.get_shape())
            if int(t_shape[0]) != int(shape[0]):
                raise ValueError(
                    f"tap_{idx} has {t_shape[0]} rows, expected {shape[0]} to match hiddens"
                )
        dtype_name = meta.get("dtype", "bfloat16")
        dtype = cast(torch.dtype, getattr(torch, dtype_name, torch.bfloat16))
        return cls(handle, h_slice, t_slices, ranges, int(shape[1]), dtype, meta)

    @classmethod
    def from_tensors(
        cls,
        keys: Sequence[str],
        offsets: Sequence[int],
        hiddens: Float[Tensor, "total hidden"],
        *,
        taps: Mapping[int, Float[Tensor, "total hidden"]] = {},
        metadata: Mapping[str, str] = {},
    ) -> "TeacherCache":
        ranges = _build_ranges(keys, offsets, int(hiddens.shape[0]))
        for idx, buf in taps.items():
            if int(buf.shape[0]) != int(hiddens.shape[0]):
                raise ValueError(
                    f"tap_{idx} has {buf.shape[0]} rows, "
                    f"expected {hiddens.shape[0]} to match hiddens"
                )
        return cls(
            None,
            hiddens,
            dict(taps),
            ranges,
            int(hiddens.shape[1]),
            hiddens.dtype,
            dict(metadata),
        )

    @classmethod
    def save(
        cls,
        path: Path,
        keys: Sequence[str],
        offsets: Sequence[int],
        hiddens: Float[Tensor, "total hidden"],
        *,
        taps: Mapping[int, Float[Tensor, "total hidden"]] = {},
        metadata: Mapping[str, str] = {},
    ) -> "TeacherCache":
        _build_ranges(keys, offsets, int(hiddens.shape[0]))
        tensors: dict[str, Tensor] = {
            "hiddens": hiddens,
            "offsets": torch.tensor(offsets, dtype=torch.int64),
        }
        for idx, buf in taps.items():
            if int(buf.shape[0]) != int(hiddens.shape[0]):
                raise ValueError(
                    f"tap_{idx} has {buf.shape[0]} rows, "
                    f"expected {hiddens.shape[0]} to match hiddens"
                )
            tensors[f"tap_{idx}"] = buf
        full_meta = dict(metadata) | {
            "tap_layers": json.dumps(list(taps)),
            "keys": json.dumps(list(keys)),
            "dtype": str(hiddens.dtype).removeprefix("torch."),
        }
        write_atomically(path, lambda tmp: save_file(tensors, str(tmp), metadata=full_meta))
        return cls.open(path, tap_layers=list(taps))

    def get(self, key: str, device: torch.device) -> Float[Tensor, "token hidden"]:
        start, end = self._ranges[key]
        if end == start:
            return torch.empty((0, self._hidden_dim), dtype=self._dtype, device=device)
        return cast(Tensor, self._hiddens[start:end]).to(device, non_blocking=True)

    def get_taps(self, key: str, device: torch.device) -> dict[int, Float[Tensor, "token hidden"]]:
        if not self._taps:
            return {}
        start, end = self._ranges[key]
        if end == start:
            empty = torch.empty((0, self._hidden_dim), dtype=self._dtype, device=device)
            return dict.fromkeys(self._taps, empty)
        return {
            idx: cast(Tensor, sl[start:end]).to(device, non_blocking=True)
            for idx, sl in self._taps.items()
        }
