# Chunked masked KL divergence loss for distillation without materializing full-vocab intermediates.

from typing import Any

import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Bool, Float
from torch import Tensor

_KL_CHUNK_ROWS = 128


def _per_example_kl(
    student_logits: Tensor,
    teacher_logprobs: Tensor,
    real: Tensor,
) -> tuple[Tensor, Tensor]:
    batch, tokens, _ = student_logits.shape
    total = batch * tokens
    s_flat = rearrange(student_logits, "batch token vocab -> (batch token) vocab")
    t_flat = rearrange(teacher_logprobs, "batch token vocab -> (batch token) vocab")
    m_flat = rearrange(real, "batch token -> (batch token)")
    per_token = torch.empty(total, dtype=student_logits.dtype, device=student_logits.device)
    for start in range(0, total, _KL_CHUNK_ROWS):
        end = min(start + _KL_CHUNK_ROWS, total)
        m = m_flat[start:end]
        m_col = m[:, None]
        s = torch.where(m_col, s_flat[start:end], 0.0)
        t = torch.where(m_col, t_flat[start:end], 0.0)
        log_q = F.log_softmax(s, dim=-1)
        kl = F.kl_div(log_q, t, log_target=True, reduction="none").sum(-1)
        per_token[start:end] = torch.where(m, kl, 0.0)
    counts = real.sum(1).clamp(min=1)
    return rearrange(per_token, "(b t) -> b t", b=batch).sum(1) / counts, counts


# Custom PyTorch autograd function (hence static forward/backward invoked via MaskedKL.apply).
# Processes 128 rows at a time with an analytical backward so vocab-wide fp32 temporaries stay
# small and padded positions (which may contain NaN/inf) are masked out without boolean indexing.
class MaskedKL(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        student_logits: Tensor,
        teacher_logprobs: Tensor,
        real: Tensor,
    ) -> Tensor:
        per_example, counts = _per_example_kl(student_logits, teacher_logprobs, real)
        ctx.save_for_backward(student_logits, teacher_logprobs, real, counts)
        return per_example.mean()

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor | None, None, None]:  # type: ignore[override]
        student_logits, teacher_logprobs, real, counts = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None
        batch, tokens, _ = student_logits.shape
        total = batch * tokens
        s_flat = rearrange(student_logits, "batch token vocab -> (batch token) vocab")
        t_flat = rearrange(teacher_logprobs, "batch token vocab -> (batch token) vocab")
        m_flat = rearrange(real, "batch token -> (batch token)")
        scale = (grad_output / (batch * counts.to(student_logits.dtype)))[:, None]
        scale_flat = torch.where(
            m_flat, rearrange(scale.expand(batch, tokens), "b t -> (b t)"), 0.0
        )
        grad_s = torch.empty_like(s_flat)
        for start in range(0, total, _KL_CHUNK_ROWS):
            end = min(start + _KL_CHUNK_ROWS, total)
            m = m_flat[start:end]
            m_col = m[:, None]
            s = torch.where(m_col, s_flat[start:end], 0.0)
            t = torch.where(m_col, t_flat[start:end], 0.0)
            p = t.exp()
            q = F.softmax(s, dim=-1)
            chunk = (p.sum(-1, keepdim=True) * q - p) * scale_flat[start:end, None]
            grad_s[start:end] = torch.where(m_col, chunk, 0.0)
        return rearrange(grad_s, "(b t) v -> b t v", b=batch), None, None


# Mean KL(teacher || student) per example over positions where `real` is True.
# Pass fp32 inputs: summing probabilities and log-probs over a ~150k vocabulary in bf16 (only 7
# mantissa bits) loses precision and distorts small KL values.
# Callers must reject empty continuations on CPU up front; checking `real.any()` or boolean-indexing
# `student_logits[real]` on GPU would force a blocking CPU-GPU sync on every micro-batch.
def kl_to_teacher(
    student_logits: Float[Tensor, "batch token vocab"],
    teacher_logprobs: Float[Tensor, "batch token vocab"],
    real: Bool[Tensor, "batch token"],
) -> Float[Tensor, ""]:
    out = MaskedKL.apply(student_logits, teacher_logprobs, real)
    assert isinstance(out, Tensor)
    return out


@torch.no_grad()
def kl_to_teacher_per_example(
    student_logits: Float[Tensor, "batch token vocab"],
    teacher_logprobs: Float[Tensor, "batch token vocab"],
    real: Bool[Tensor, "batch token"],
) -> Float[Tensor, " batch"]:
    per_example, _ = _per_example_kl(student_logits, teacher_logprobs, real)
    return per_example
