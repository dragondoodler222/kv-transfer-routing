from dataclasses import replace
from pathlib import Path

import pytest
import torch

from kvrelay.engine.dense.kernels import (
    ATTENTION_WORKSPACE_BYTES,
    BLACKWELL_LONG_QUERY_TOKENS,
    AttentionBackend,
    AttentionKernels,
    CutlassMoE,
    KernelDispatch,
    TrtllmBf16MoE,
)
from kvrelay.engine.dense.model import DenseModel, _autotune_cache  # pyright: ignore[reportPrivateUsage]
from kvrelay.kvcache import RoPE
from kvrelay.models import ModelShape

DENSE = ModelShape(
    layers=4,
    heads=16,
    kv_heads=4,
    head_dim=128,
    hidden=2048,
    intermediate=6144,
    vocab=1000,
    rms_eps=1e-6,
    rope=RoPE(1e6),
    qk_norm=True,
    tied_embeddings=False,
)

MOE = replace(
    DENSE,
    experts=128,
    experts_per_token=8,
    expert_intermediate=768,
    normalize_routing=True,
)


def test_hopper_dense_and_moe_dispatch() -> None:
    dense = KernelDispatch.for_capability(DENSE, (9, 0))
    assert dense.attention == AttentionKernels(
        prefill=AttentionBackend.FA3, decode=AttentionBackend.FA2
    )
    assert dense.attention.workspace_bytes() == 2 * ATTENTION_WORKSPACE_BYTES
    assert dense.moe is None

    moe = KernelDispatch.for_capability(MOE, (9, 0))
    assert moe.attention.prefill == AttentionBackend.FA3
    assert moe.attention.decode == AttentionBackend.FA2
    assert moe.attention.long_prefill is None
    assert isinstance(moe.moe, CutlassMoE)
    assert moe.moe == CutlassMoE(fused_finalize=False)
    assert moe.moe.weight_shapes(MOE) == ((128, 1536, 2048), (128, 2048, 768))

    narrow = KernelDispatch.for_capability(replace(DENSE, head_dim=32), (9, 0))
    assert narrow.attention.prefill == AttentionBackend.FA2
    assert narrow.attention.decode == AttentionBackend.FA2


@pytest.mark.parametrize("capability", [(10, 0), (10, 3)])
def test_blackwell_dense_and_moe_dispatch(capability: tuple[int, int]) -> None:
    dense = KernelDispatch.for_capability(DENSE, capability)
    assert dense.attention == AttentionKernels(
        prefill=AttentionBackend.FA2,
        long_prefill=AttentionBackend.TRTLLM_GEN,
        long_prefill_tokens=BLACKWELL_LONG_QUERY_TOKENS,
        decode=AttentionBackend.CUTE_DSL,
    )
    assert dense.attention.workspace_bytes() == 3 * ATTENTION_WORKSPACE_BYTES
    assert dense.moe is None

    moe = KernelDispatch.for_capability(MOE, capability)
    assert isinstance(moe.moe, TrtllmBf16MoE)
    assert moe.moe.weight_shapes(MOE) == ((128, 32, 1536, 64), (128, 12, 2048, 64))
    assert moe.moe.workspace_bytes(MOE, 8192, torch.device("cpu")) == 0


def test_blackwell_falls_back_when_shape_constraints_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    for shape in (
        replace(MOE, normalize_routing=False),
        replace(MOE, hidden=192),
        replace(MOE, expert_intermediate=192),
        replace(MOE, experts=4),
        replace(MOE, experts=12),
    ):
        assert isinstance(KernelDispatch.for_capability(shape, (10, 0)).moe, CutlassMoE)

    narrow = KernelDispatch.for_capability(replace(DENSE, head_dim=64), (10, 0))
    assert narrow.attention.long_prefill is None
    assert narrow.attention.decode == AttentionBackend.FA2
    assert narrow.attention.workspace_bytes() == 2 * ATTENTION_WORKSPACE_BYTES

    cpu = KernelDispatch.for_device(MOE, torch.device("cpu"))
    assert cpu.attention.long_prefill is None
    assert isinstance(cpu.moe, CutlassMoE)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    cuda = KernelDispatch.for_device(MOE, torch.device("cuda:0"))
    assert cuda.attention.long_prefill == AttentionBackend.TRTLLM_GEN
    assert isinstance(cuda.moe, TrtllmBf16MoE)


def test_kernel_validation_and_moe_mismatch() -> None:
    for bad_kwargs, match in (
        ({"long_prefill": AttentionBackend.TRTLLM_GEN}, "set together"),
        ({"long_prefill_tokens": 256}, "set together"),
        ({"long_prefill": AttentionBackend.TRTLLM_GEN, "long_prefill_tokens": 1}, "at least 2"),
    ):
        with pytest.raises(ValueError, match=match):
            AttentionKernels(prefill=AttentionBackend.FA2, **bad_kwargs)  # type: ignore[arg-type]

    cutlass = CutlassMoE()
    w13 = torch.empty((2, 4, 8), dtype=torch.bfloat16)
    w2 = torch.empty((2, 8, 2), dtype=torch.bfloat16)
    assert cutlass.pack_weights(w13, w2) == (w13, w2)
    assert TrtllmBf16MoE().scratch_elements(MOE) > cutlass.scratch_elements(MOE) > 0

    dense_dispatch = KernelDispatch(attention=AttentionKernels(prefill=AttentionBackend.FA2))
    moe_dispatch = KernelDispatch(
        attention=AttentionKernels(prefill=AttentionBackend.FA2), moe=cutlass
    )
    with torch.device("meta"):
        with pytest.raises(ValueError, match="MoE models require a MoE kernel"):
            DenseModel(MOE, 128, kernels=dense_dispatch)
        with pytest.raises(ValueError, match="dense models cannot be constructed"):
            DenseModel(DENSE, 128, kernels=moe_dispatch)


def test_autotune_cache_partitions_by_arch_and_gpu_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FLASHINFER_WORKSPACE_BASE", str(tmp_path))
    assert _autotune_cache(torch.device("cpu")) is None

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "NVIDIA B300 SXM6 AC")
    cached = _autotune_cache(torch.device("cuda:0"))
    assert cached is not None
    assert cached == str(tmp_path / "sm103" / "flashinfer-autotune-nvidia-b300-sxm6-ac.json")
    assert Path(cached).parent.is_dir()

    monkeypatch.delenv("FLASHINFER_WORKSPACE_BASE")
    assert _autotune_cache(torch.device("cuda:0")) is None


def test_cute_dsl_decode_zeroes_caller_out_buffers_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from typing import Any

    from flashinfer import BatchDecodeWithPagedKVCacheWrapper, BatchPrefillWithPagedKVCacheWrapper

    from kvrelay.engine.dense import attention as attention_mod
    from kvrelay.engine.dense.attention import FlashInferAttention
    from kvrelay.engine.dense.cache import PagedKVArena, PageTables, StepPages

    class _FakeRun:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.backend = kwargs.get("backend")

        def plan(self, *args: Any, **kwargs: Any) -> None:
            pass

        def run(  # pyright: ignore[reportIncompatibleMethodOverride]
            self,
            q: torch.Tensor,
            paged_kv_cache: tuple[torch.Tensor, torch.Tensor],
            *args: Any,
            out: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            if out is None:
                return q.clone()
            # Accumulate into `out` to expose any unzeroed caller buffer.
            out.add_(q)
            return out

    class _FakePrefill(_FakeRun, BatchPrefillWithPagedKVCacheWrapper):  # pyright: ignore[reportIncompatibleMethodOverride]
        pass

    class _FakeDecode(_FakeRun, BatchDecodeWithPagedKVCacheWrapper):  # pyright: ignore[reportIncompatibleMethodOverride]
        pass

    monkeypatch.setattr(attention_mod, "BatchPrefillWithPagedKVCacheWrapper", _FakePrefill)
    monkeypatch.setattr(attention_mod, "BatchDecodeWithPagedKVCacheWrapper", _FakeDecode)

    class _FakeArena(PagedKVArena):
        def __init__(self) -> None:
            self.keys = torch.empty((1, 0))
            self.values = torch.empty((1, 0))

        def append(
            self,
            layer: int,
            tables: PageTables,
            rows: torch.Tensor,
            positions: torch.Tensor,
            keys: torch.Tensor,
            values: torch.Tensor,
        ) -> None:
            pass

    device = torch.device("cpu")
    arena = _FakeArena()
    tables = PageTables(
        torch.tensor([0, 1, 2], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([1, 1], dtype=torch.int32),
    )

    # Pure-decode step: cute-dsl zeroes caller `out`, FA2 leaves `out` unzeroed.
    decode_pages = StepPages(
        tables=tables,
        host_qo_indptr=torch.tensor([0, 1, 2], dtype=torch.int32),
        host_kv_indptr=torch.tensor([0, 1, 2], dtype=torch.int32),
        host_last_page_lengths=torch.tensor([1, 1], dtype=torch.int32),
        rows=torch.tensor([0, 1], dtype=torch.int32),
        positions=torch.tensor([0, 0], dtype=torch.int32),
    )
    queries = torch.ones((2, 2, 4), dtype=torch.bfloat16)
    empty = torch.empty(0)

    cute = FlashInferAttention(
        DENSE,
        device,
        kernels=AttentionKernels(prefill=AttentionBackend.FA2, decode=AttentionBackend.CUTE_DSL),
    )
    cute.plan(decode_pages)
    cute_out = torch.full_like(queries, 10.0)
    assert torch.equal(
        cute.attend(arena, decode_pages, out=cute_out)(0, queries, empty, empty), queries
    )

    fa2 = FlashInferAttention(
        DENSE,
        device,
        kernels=AttentionKernels(prefill=AttentionBackend.FA2, decode=AttentionBackend.FA2),
    )
    fa2.plan(decode_pages)
    fa2_out = torch.full_like(queries, 10.0)
    assert torch.equal(
        fa2.attend(arena, decode_pages, out=fa2_out)(0, queries, empty, empty),
        torch.full_like(queries, 11.0),
    )

    # Mixed step (1 decode row + 1 prefill row of 2 tokens): only the cute-dsl decode slice zeroes.
    mixed_pages = StepPages(
        tables=tables,
        host_qo_indptr=torch.tensor([0, 1, 3], dtype=torch.int32),
        host_kv_indptr=torch.tensor([0, 1, 2], dtype=torch.int32),
        host_last_page_lengths=torch.tensor([1, 2], dtype=torch.int32),
        rows=torch.tensor([0, 1, 1], dtype=torch.int32),
        positions=torch.tensor([0, 0, 1], dtype=torch.int32),
    )
    mixed_q = torch.ones((3, 2, 4), dtype=torch.bfloat16)
    cute.plan(mixed_pages)
    mixed_out = torch.full_like(mixed_q, 10.0)
    result = cute.attend(arena, mixed_pages, out=mixed_out)(0, mixed_q, empty, empty)
    assert torch.equal(result[:1], torch.ones((1, 2, 4), dtype=torch.bfloat16))
    assert torch.equal(result[1:], torch.full((2, 2, 4), 11.0, dtype=torch.bfloat16))
