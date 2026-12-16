from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from kvrelay.engine.dense import kernels, memory
from kvrelay.engine.dense.cache import PAGE_TOKENS
from kvrelay.engine.dense.kernels import ATTENTION_WORKSPACE_BYTES, KernelDispatch
from kvrelay.engine.dense.memory import RunnerPlan, overhead_bytes, shared_runners
from kvrelay.engine.dense.runner import CHUNK_TOKENS, DenseRunner, forward_tokens
from kvrelay.kvcache import RoPE
from kvrelay.models import ModelShape

# 1 layer * 2 (K/V) * 2 kv_heads * 128 dim * 2 bytes = 1024 bytes/token.
DENSE_SHAPE = ModelShape(
    layers=1,
    heads=4,
    kv_heads=2,
    head_dim=128,
    hidden=256,
    intermediate=512,
    vocab=128,
    rms_eps=1e-6,
    rope=RoPE(1e6),
    qk_norm=True,
    tied_embeddings=False,
)
MOE_SHAPE = replace(
    DENSE_SHAPE,
    experts=16,
    experts_per_token=4,
    expert_intermediate=256,
    normalize_routing=True,
)
TOKEN_BYTES = DENSE_SHAPE.kv_bytes_per_token
assert TOKEN_BYTES == 1024


# Subclasses DenseRunner to satisfy runtime isinstance checks.
class _Built(DenseRunner):
    def __init__(self, path: Path, device: torch.device, **settings: Any) -> None:
        self.settings = settings


@pytest.fixture
def device(monkeypatch: pytest.MonkeyPatch) -> torch.device:
    monkeypatch.setattr(ModelShape, "load", lambda path: DENSE_SHAPE)
    monkeypatch.setattr(memory, "overhead_bytes", lambda *args, **kwargs: 0)
    monkeypatch.setattr(memory, "DenseRunner", _Built)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return torch.device("cpu")


def _free(monkeypatch: pytest.MonkeyPatch, pages: float) -> None:
    free = int(pages * PAGE_TOKENS * TOKEN_BYTES)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, free))


def _build(
    plans: dict[str, RunnerPlan], device: torch.device, max_pages: int | None = None
) -> dict[str, int]:
    runners = shared_runners(
        plans,
        device,
        memory=1.0,
        max_batch_size=4,
        context_length=256,
        cuda_graphs=False,
        max_pages=max_pages,
    )
    pages: dict[str, int] = {}
    for key, runner in runners.items():
        assert isinstance(runner, _Built)
        pages[key] = runner.settings["pages"]
    return pages


def test_every_runner_gets_a_page(monkeypatch: pytest.MonkeyPatch, device: torch.device) -> None:
    halves = {"a": RunnerPlan(Path("a"), 0.5), "b": RunnerPlan(Path("b"), 0.5)}
    _free(monkeypatch, 1.5)
    with pytest.raises(MemoryError):
        _build(halves, device)
    _free(monkeypatch, 0.5)
    with pytest.raises(MemoryError):
        _build({"a": RunnerPlan(Path("a"), 0.5)}, device)
    _free(monkeypatch, 4)
    assert _build(halves, device) == {"a": 2, "b": 2}
    doubled = {"a": RunnerPlan(Path("a"), 2.0), "b": RunnerPlan(Path("b"), 2.0)}
    assert _build(doubled, device) == {"a": 2, "b": 2}
    fixed = {"a": RunnerPlan(Path("a"), 0.0, tokens=10), "b": RunnerPlan(Path("b"), 1.0)}
    assert _build(fixed, device) == {"a": 1, "b": 3}


def test_rejects_an_empty_page_cap(monkeypatch: pytest.MonkeyPatch, device: torch.device) -> None:
    _free(monkeypatch, 4)
    with pytest.raises(ValueError, match="at least one page"):
        _build({"a": RunnerPlan(Path("a"), 1.0)}, device, max_pages=0)
    assert _build({"a": RunnerPlan(Path("a"), 1.0)}, device, max_pages=3) == {"a": 3}


def test_moe_workspace_comes_out_of_the_cache(
    monkeypatch: pytest.MonkeyPatch, device: torch.device
) -> None:
    monkeypatch.setattr(ModelShape, "load", lambda path: MOE_SHAPE)
    sized: list[tuple[int, bool]] = []

    def workspace(
        max_tokens: int,
        hidden: int,
        inner: int,
        experts: int,
        top_k: int,
        *,
        use_fused_finalize: bool,
        **kwargs: Any,
    ) -> int:
        assert (hidden, inner, experts, top_k) == (
            MOE_SHAPE.hidden,
            MOE_SHAPE.expert_intermediate,
            MOE_SHAPE.experts,
            MOE_SHAPE.experts_per_token,
        )
        assert kwargs["device"] == device
        sized.append((max_tokens, use_fused_finalize))
        return 2 * PAGE_TOKENS * TOKEN_BYTES

    monkeypatch.setattr(kernels, "cutlass_fused_moe_workspace_size", workspace)
    _free(monkeypatch, 4)
    assert _build({"a": RunnerPlan(Path("a"), 1.0)}, device) == {"a": 2}
    assert sized == [(forward_tokens(CHUNK_TOKENS, 4), False)]


def test_blackwell_trtllm_moe_skips_cutlass_workspace(
    monkeypatch: pytest.MonkeyPatch, device: torch.device
) -> None:
    monkeypatch.setattr(ModelShape, "load", lambda path: MOE_SHAPE)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda on: (10, 0))
    monkeypatch.setattr(
        kernels,
        "cutlass_fused_moe_workspace_size",
        lambda *args, **kwargs: pytest.fail("TRT-LLM MoE should not query CUTLASS workspace"),
    )
    _free(monkeypatch, 4)
    assert _build({"a": RunnerPlan(Path("a"), 1.0)}, torch.device("cuda:0")) == {"a": 4}


def test_overhead_bytes_grows_for_blackwell_and_graphs() -> None:
    hopper = KernelDispatch.for_capability(MOE_SHAPE, (9, 0))
    blackwell = KernelDispatch.for_capability(MOE_SHAPE, (10, 0))
    hopper_bytes = overhead_bytes(MOE_SHAPE, 128, 4, False, 0, False, kernels=hopper)
    blackwell_bytes = overhead_bytes(MOE_SHAPE, 128, 4, False, 0, False, kernels=blackwell)
    assert blackwell_bytes > hopper_bytes + ATTENTION_WORKSPACE_BYTES

    dense_hopper = KernelDispatch.for_capability(DENSE_SHAPE, (9, 0))
    no_graphs = overhead_bytes(DENSE_SHAPE, 512, 8, False, 0, False, kernels=dense_hopper)
    with_graphs = overhead_bytes(DENSE_SHAPE, 512, 8, True, 0, False, kernels=dense_hopper)
    assert with_graphs > no_graphs


def test_budget_reserves_batched_inject_and_chunked_projection() -> None:
    from kvrelay.routes import Route

    compact = ModelShape.features(layers=4, width=512, vocab=1000)
    sized = memory.budget(
        [(Route.TARGET, Route.TRANSFER)],
        context_length=32768,
        mapped=[compact],
    )
    # 128 MiB gathered (32768 * 4096 B/tok) + 256 MiB headroom + 32 MiB workspace.
    assert sized.reserves[Route.TARGET] == (
        32768 * 4096 + memory.NON_ROTARY_MAPPING_HEADROOM_BYTES + memory.INJECT_WORKSPACE_BYTES
    )
