# pyright: reportMissingImports=false, reportMissingParameterType=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownParameterType=false, reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false
# Fused in-place key RMSNorm kernel (imported lazily on CUDA so CPU installs need no triton).

from typing import Any, cast, no_type_check

import torch
import triton
import triton.language as tl
from jaxtyping import BFloat16, Float
from torch import Tensor


# @no_type_check keeps pytest's jaxtyping import hook from wrapping the Triton JIT function.
@triton.jit
@no_type_check
def _key_scale_kernel(
    keys_ptr,
    inv_scale_ptr,
    rows_per_layer,
    rms_eps,
    dim: tl.constexpr,
    block_rows: tl.constexpr,
    block_dim: tl.constexpr,
):
    row_start = tl.program_id(0) * block_rows
    layer_idx = tl.program_id(1).to(tl.int64)
    rows = row_start + tl.arange(0, block_rows)
    cols = tl.arange(0, block_dim)
    row_mask = rows < rows_per_layer
    col_mask = cols < dim
    mask = row_mask[:, None] & col_mask[None, :]

    s = tl.load(inv_scale_ptr + layer_idx * dim + cols, mask=col_mask, other=0.0)
    offsets = (layer_idx * rows_per_layer + rows.to(tl.int64))[:, None] * dim + cols[None, :]
    k = tl.load(keys_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scaled = k * s[None, :]
    normed = tl.sum(scaled * scaled, axis=1)
    out = k * tl.rsqrt(normed + rms_eps)[:, None]
    tl.store(keys_ptr + offsets, out.to(keys_ptr.dtype.element_ty), mask=mask)


def scale_keys_inplace_cuda(
    keys: BFloat16[Tensor, "c token head dim"],
    inv_scale: Float[Tensor, "c dim"],
    rms_eps: float,
) -> None:
    count, tokens, heads, dim = keys.shape
    rows_per_layer = tokens * heads
    if count == 0 or rows_per_layer == 0 or dim == 0:
        return
    if not keys.is_cuda or inv_scale.device != keys.device:
        raise ValueError(f"keys ({keys.device}) and inv_scale ({inv_scale.device}) must be on CUDA")
    if inv_scale.dtype != torch.float32:
        raise ValueError(f"inv_scale must be float32, got {inv_scale.dtype}")
    if tuple(inv_scale.shape) != (count, dim):
        raise ValueError(f"inv_scale is {tuple(inv_scale.shape)}, expected {(count, dim)}")
    if not keys.is_contiguous():
        raise ValueError("keys must be contiguous for in-place CUDA key scaling")
    scale = inv_scale if inv_scale.is_contiguous() else inv_scale.contiguous()
    block_rows = 4
    block_dim = 1 << (dim - 1).bit_length()
    grid = ((rows_per_layer + block_rows - 1) // block_rows, count)
    cast(Any, _key_scale_kernel)[grid](
        keys,
        scale,
        rows_per_layer,
        rms_eps,
        dim=dim,
        block_rows=block_rows,
        block_dim=block_dim,
        num_warps=4,
    )
