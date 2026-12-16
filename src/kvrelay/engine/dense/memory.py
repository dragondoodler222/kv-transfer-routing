# GPU memory budgeting for co-located dense runners: reserves weights, workspaces, and
# captures, then splits remaining memory into paged KV caches.
import gc
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from kvrelay.engine.dense.cache import PAGE_TOKENS, pages_needed
from kvrelay.engine.dense.kernels import KernelDispatch
from kvrelay.engine.dense.runner import (
    CHUNK_TOKENS,
    MAX_INJECT_BATCH_BYTES,
    MAX_INJECT_BATCH_TOKENS,
    DenseRunner,
    forward_tokens,
    graph_rows,
    piecewise_buckets,
)
from kvrelay.mappers import mapping_scratch_bytes
from kvrelay.models import ModelShape
from kvrelay.routes import Route

CAPTURE_TOKENS = 4 * CHUNK_TOKENS
# FlashInfer int workspace per decode graph wrapper.
GRAPH_WRAPPER_BYTES = 8 * 1024**2
# Estimated CUDA graph executable and workspace overhead per captured piecewise layer graph.
PIECEWISE_GRAPH_BYTES = 2 * 1024**2
# cuBLAS workspace reserved for `_inject_stream` when overlapping injection with prefill.
INJECT_WORKSPACE_BYTES = 32 * 1024**2
# Projection and conv temporary headroom for non-rotary feature sources.
NON_ROTARY_MAPPING_HEADROOM_BYTES = 256 * 1024**2
# The relay queues at most this many prefill chunks in each engine. An export buffer holds a
# source request's copied K/V until the target maps it. It must fit that many chunks.
INFLIGHT_STEPS = 2


def export_tokens(context_length: int) -> int:
    return pages_needed(max(context_length, INFLIGHT_STEPS * CHUNK_TOKENS)) * PAGE_TOKENS


@dataclass(frozen=True)
class Budget:
    shares: dict[Route, float]
    tokens: dict[Route, int]
    reserves: dict[Route, int]


# Splits cache evenly across answering roles and reserves mapper and capture scratch.
def budget(
    served: Iterable[tuple[Route, Route]],
    context_length: int,
    mapped: Iterable[ModelShape] = (),
) -> Budget:
    weights: dict[Route, float] = {}
    fixed: dict[Route, int] = {}
    for role, relay_route in served:
        answering = Route.TARGET if relay_route == Route.TRANSFER else relay_route
        if role == answering:
            weights[role] = weights.get(role, 0.0) + 1.0
        elif role == Route.SOURCE and relay_route == Route.TRANSFER:
            fixed[role] = export_tokens(context_length)
    roles = [role for role in (Route.SOURCE, Route.TARGET) if role in weights or role in fixed]
    shares = {role: weights.get(role, 0.0) for role in roles}
    tokens = {role: fixed.get(role, 0) for role in roles}
    reserves = dict.fromkeys(roles, 0)
    for source in mapped:
        # Match `_inject`'s dual token/byte sub-batch cap and reserve the chunked projection
        # scratch plus the inject stream's cuBLAS workspace when overlapping with prefill.
        source_bpt = source.kv_bytes_per_token // (1 if source.rotary else 2)
        inject_tokens = min(MAX_INJECT_BATCH_TOKENS, max(1, MAX_INJECT_BATCH_BYTES // source_bpt))
        mapping_bytes = (
            mapping_scratch_bytes(source, inject_tokens)
            if source.rotary
            else inject_tokens * source_bpt + NON_ROTARY_MAPPING_HEADROOM_BYTES
        )
        reserve = mapping_bytes + INJECT_WORKSPACE_BYTES
        reserves[Route.TARGET] = max(reserves[Route.TARGET], reserve)
    return Budget(shares, tokens, reserves)


def overhead_bytes(
    shape: ModelShape,
    chunk_tokens: int,
    max_batch_size: int,
    cuda_graphs: bool,
    reserve_bytes: int,
    captures: bool,
    kernels: KernelDispatch,
) -> int:
    mlp = kernels.moe.scratch_elements(shape) if kernels.moe is not None else 3 * shape.intermediate
    max_step_tokens = forward_tokens(chunk_tokens, max_batch_size)
    forward = max_step_tokens * (mlp + 4 * shape.hidden) * 2
    logits = max_batch_size * shape.vocab * (2 + 4 + 4)
    attention = kernels.attention.workspace_bytes()
    # Double transient forward and logit allocations to leave headroom for allocator fragmentation;
    # any persistent MoE workspace is subtracted separately in shared_runners.
    overhead = attention + 2 * (forward + logits) + reserve_bytes
    if captures:
        overhead += CAPTURE_TOKENS * shape.kv_bytes_per_token
    if cuda_graphs:
        rows = graph_rows(max_batch_size)
        buckets = piecewise_buckets(forward_tokens(chunk_tokens, max_batch_size))
        # Piecewise staging buffers (bf16): residual + hidden, queries + attended, keys + values.
        piecewise_bytes_per_token = (
            2 * shape.hidden + 2 * (shape.heads + shape.kv_heads) * shape.head_dim
        ) * 2
        overhead += max(buckets) * piecewise_bytes_per_token
        # Piecewise capture pins one peak activation slab inside PyTorch's private graph pool.
        overhead += max(buckets) * (mlp + 4 * shape.hidden) * 2
        overhead += len(buckets) * (shape.layers + 1) * PIECEWISE_GRAPH_BYTES
        # Shared fp32 logits buffer + largest graph temporaries.
        overhead += 3 * max(rows) * shape.vocab * 4
        overhead += len(rows) * GRAPH_WRAPPER_BYTES
    return overhead


@dataclass(frozen=True)
class RunnerPlan:
    path: Path
    share: float
    captures: bool = False
    reserve_bytes: int = 0
    tokens: int = 0

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.share)
            or self.share < 0
            or self.tokens < 0
            or not (self.share or self.tokens)
        ):
            raise ValueError(f"{self.path}: a runner needs a share or fixed tokens of the cache")


# Grants each runner its fixed `tokens`, then splits remaining budget by `share` (or `tokens`).
def shared_runners[K](
    plans: Mapping[K, RunnerPlan],
    device: torch.device,
    *,
    memory: float,
    max_batch_size: int,
    context_length: int,
    cuda_graphs: bool,
    max_pages: int | None = None,
) -> dict[K, DenseRunner]:
    if not math.isfinite(memory) or not 0 < memory <= 1.0:
        raise ValueError(f"memory fraction must be in (0, 1], got {memory}")
    if max_pages is not None and max_pages < 1:
        raise ValueError(f"a runner's cache needs at least one page, not {max_pages}")
    shapes = {key: ModelShape.load(plan.path) for key, plan in plans.items()}
    # Reclaim dropped runners before measuring free GPU memory.
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(device)
    budget = free - total * (1 - memory)
    for key, plan in plans.items():
        kernels = KernelDispatch.for_device(shapes[key], device)
        # Shard sizes bound peak load memory before bf16 conversion.
        budget -= sum(file.stat().st_size for file in plan.path.glob("*.safetensors"))
        budget -= overhead_bytes(
            shapes[key],
            CHUNK_TOKENS,
            max_batch_size,
            cuda_graphs,
            plan.reserve_bytes,
            captures=plan.captures,
            kernels=kernels,
        )
        if kernels.moe is not None:
            tokens = forward_tokens(CHUNK_TOKENS, max_batch_size)
            budget -= kernels.moe.workspace_bytes(shapes[key], tokens, device)
    fixed_pages: dict[K, int] = {}
    fixed_bytes = 0
    for key, plan in plans.items():
        fixed_pages[key] = pages_needed(plan.tokens)
        fixed_bytes += fixed_pages[key] * PAGE_TOKENS * shapes[key].kv_bytes_per_token
    if budget < fixed_bytes:
        needed = ", ".join(f"{plan.tokens} for {key}" for key, plan in plans.items() if plan.tokens)
        raise MemoryError(
            f"the caches' fixed tokens ({needed}) take {fixed_bytes / 1024**3:.1f} GiB, but the"
            f" models leave {max(budget, 0) / 1024**3:.1f} GiB of {memory:.0%} of the GPU's memory"
        )
    rest = budget - fixed_bytes
    weights = {key: plan.share for key, plan in plans.items()}
    shared = any(weights.values())
    if not shared:
        weights = {key: float(plan.tokens) for key, plan in plans.items()}
    token_bytes = sum(weights[key] * shapes[key].kv_bytes_per_token for key in plans)
    # Resin requires at least one page per runner.
    pages: dict[K, int] = {}
    for key in plans:
        pages[key] = fixed_pages[key] + int(rest / token_bytes * weights[key]) // PAGE_TOKENS
        if pages[key] < 1:
            raise MemoryError(f"the models don't fit in {memory:.0%} of the GPU's memory")
    runners: dict[K, DenseRunner] = {}
    for key, plan in plans.items():
        runners[key] = DenseRunner(
            plan.path,
            device,
            pages=pages[key] if max_pages is None else min(pages[key], max_pages),
            max_batch_size=max_batch_size,
            context_length=context_length,
            cuda_graphs=cuda_graphs,
        )
    return runners
