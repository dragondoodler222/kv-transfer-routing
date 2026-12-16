from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest
import torch
from jaxtyping import BFloat16, Int
from resin import BatchPhase, BatchPlan, CacheGroupLayout, CacheGroupPlan, CacheLayout, Engine
from resin.backend.cuda.staging import TensorStager
from torch import Tensor

from helpers import CUDA, greedy, injection, random_prompt
from kvrelay.engine.dense.attention import (
    _gather_ranges,  # pyright: ignore[reportPrivateUsage]
    _subset_tables,  # pyright: ignore[reportPrivateUsage]
    padded_pages,
)
from kvrelay.engine.dense.cache import PAGE_TOKENS, HostPages, PageTables, StepPages, pages_needed
from kvrelay.engine.dense.runner import (
    Capture,
    DenseRunner,
    InjectedPiece,
    Injection,
    InjectionPlan,
    plan_injections,
)
from kvrelay.kvcache import SequenceKV
from kvrelay.mappers import IdentityMapper, MappedLayerStream

LAYOUT = CacheLayout(parent_capacity=8, groups=[CacheGroupLayout(PAGE_TOKENS)])


# Resin's stager pins host memory, which needs CUDA.
class _CPUStager(TensorStager):
    def _host_buffer(self, name: str, shape: Sequence[int], dtype: torch.dtype) -> Tensor:
        return torch.empty(tuple(shape), dtype=dtype)


def _plan(rows: list[tuple[int, int, list[int]]], phase: BatchPhase) -> BatchPlan:
    appends = [
        (pages[pos // PAGE_TOKENS], pos % PAGE_TOKENS)
        for ctx, toks, pages in rows
        for pos in range(ctx, ctx + toks)
    ]
    group = CacheGroupPlan(
        group_index=0,
        block_indptr=np.cumsum([0, *(len(p) for _, _, p in rows)]).tolist(),
        block_slab_ids=[page for _, _, pages in rows for page in pages],
        block_slotnums=[0] * sum(len(p) for _, _, p in rows),
        block_table_start_indices=[0] * len(rows),
        append_slab_ids=[p for p, _ in appends],
        append_slotnums=[0] * len(appends),
        append_block_offsets=[o for _, o in appends],
    )
    return BatchPlan(
        sequence_ids=list(range(len(rows))),
        context_lengths=[ctx for ctx, _, _ in rows],
        token_ids=[1] * len(appends),
        token_indptr=np.cumsum([0, *(toks for _, toks, _ in rows)]).tolist(),
        phase=phase,
        cache_groups=[group],
    )


def _host(plan: BatchPlan, queries: list[int] | None = None) -> HostPages:
    return HostPages.of(plan, LAYOUT, None if queries is None else np.array(queries))


def _pages(plan: BatchPlan, queries: list[int] | None = None) -> StepPages:
    return StepPages.of(_host(plan, queries), _CPUStager("cpu"))


PREFILL = _plan([(0, 70, [3, 5]), (64, 10, [2, 7])], BatchPhase.PREFILL)


def test_step_pages_and_padded_tables() -> None:
    pages = _pages(PREFILL)
    assert pages.host_qo_indptr.tolist() == [0, 70, 80]
    assert pages.host_kv_indptr.tolist() == pages.tables.kv_indptr.tolist() == [0, 2, 4]
    assert pages.tables.page_indices.tolist() == [3, 5, 2, 7]
    assert (
        pages.host_last_page_lengths.tolist() == pages.tables.last_page_lengths.tolist() == [6, 10]
    )
    assert pages.rows.tolist() == [0] * 70 + [1] * 10
    assert pages.positions.tolist() == [*range(70), *range(64, 74)]

    over = _pages(PREFILL, queries=[1, 10])
    assert over.host_qo_indptr.tolist() == [0, 1, 11]
    assert over.rows.tolist() == [0] + [1] * 10
    assert over.positions.tolist() == [69, *range(64, 74)]
    assert _host(PREFILL, queries=[1, 10]).plan_indices(PREFILL.token_indptr).tolist() == [
        69,
        *range(70, 80),
    ]

    decode = _pages(_plan([(63, 1, [4, 6])], BatchPhase.DECODE))
    assert decode.tables.page_indices.tolist() == [4]
    assert decode.host_last_page_lengths.tolist() == [64]
    assert decode.positions.tolist() == [63]

    rows, last = _host(
        _plan([(0, 70, [3, 5]), (0, 10, [2]), (64, 10, [2, 7])], BatchPhase.PREFILL),
        queries=[70, 0, 3],
    ).last_computed()
    assert rows.tolist() == [0, 2]
    assert last.tolist() == [69, 72]

    assert [pages_needed(t) for t in (1, 64, 65)] == [1, 1, 2]
    assert pages_needed(np.array([1, 64, 128, 129])).tolist() == [1, 1, 2, 3]
    assert _host(PREFILL).page_indices.dtype == np.int64

    pad = padded_pages(
        _host(_plan([(129, 1, [4, 6, 1]), (63, 1, [2, 5])], BatchPhase.DECODE)), rows=4, width=3
    )
    assert pad["kv_indptr"].tolist() == [0, 3, 4, 5, 6]
    assert pad["last_page_lengths"].tolist() == [2, 64, 1, 1]
    assert pad["page_indices"].tolist() == [4, 6, 1, 2, 0, 0]

    empty_pad = padded_pages(HostPages.empty(), rows=2, width=2)
    assert empty_pad["kv_indptr"].tolist() == [0, 1, 2]
    assert empty_pad["page_indices"].tolist() == [0, 0]


def test_subset_tables_and_gather_ranges() -> None:
    qo = torch.tensor([0, 3, 3, 5, 8], dtype=torch.int32)
    kv = torch.tensor([0, 2, 5, 6, 9], dtype=torch.int32)
    last = torch.tensor([4, 16, 8, 12], dtype=torch.int32)
    indices = torch.tensor([10, 11, 20, 21, 22, 30, 40, 41, 42], dtype=torch.int32)
    empty = torch.empty(0, dtype=torch.int32)
    pages = StepPages(qo, kv, last, PageTables(kv, indices, last), empty, empty)
    qlens, cpu = qo[1:] - qo[:-1], torch.device("cpu")

    q_ind, k_ind, k_idx, k_last, sel = _subset_tables(pages, qlens, torch.tensor([0, 1]), cpu)
    assert (q_ind.tolist(), k_ind.tolist(), k_idx.tolist(), k_last.tolist()) == (
        [0, 3, 3],
        [0, 2, 5],
        [10, 11, 20, 21, 22],
        [4, 16],
    )
    assert sel == slice(0, 3)
    assert q_ind.data_ptr() == qo.data_ptr()
    assert k_idx.data_ptr() == indices.data_ptr()

    q_ind, k_ind, k_idx, k_last, sel = _subset_tables(pages, qlens, torch.tensor([2, 3]), cpu)
    assert (q_ind.tolist(), k_ind.tolist(), k_idx.tolist(), k_last.tolist()) == (
        [0, 2, 5],
        [0, 1, 4],
        [30, 40, 41, 42],
        [8, 12],
    )
    assert k_idx.data_ptr() % 16 == 0
    assert sel == slice(3, 8)

    q_ind, k_ind, k_idx, k_last, sel = _subset_tables(pages, qlens, torch.tensor([0, 3]), cpu)
    assert (q_ind.tolist(), k_ind.tolist(), k_idx.tolist(), k_last.tolist()) == (
        [0, 3, 6],
        [0, 2, 5],
        [10, 11, 40, 41, 42],
        [4, 12],
    )
    assert isinstance(sel, torch.Tensor)
    assert sel.tolist() == [0, 1, 2, 5, 6, 7]
    assert (
        _gather_ranges(
            torch.tensor([], dtype=torch.int32), torch.tensor([], dtype=torch.int32)
        ).tolist()
        == []
    )


def _ints(*values: int) -> npt.NDArray[np.int64]:
    return np.array(values, dtype=np.int64)


def _check_writes(plan: InjectionPlan, pieces: list[InjectedPiece]) -> None:
    span_sources = [s for _, sources in plan.mappers for s in sources]
    token_sources = np.repeat(_ints(*span_sources), plan.sizes)
    gather = np.arange(len(plan.rows)) if plan.gather is None else plan.gather
    written: list[tuple[int, int]] = []
    for i, token in enumerate(gather.tolist()):
        row, pos = int(plan.rows[i]), int(plan.written[i])
        piece = next(p for p in pieces if p.row == row and p.start <= pos < p.end)
        assert token_sources[token] == piece.source
        assert plan.positions[token] == pos
        assert plan.indices[token] == piece.alignment[pos]
        written.append((row, pos))
    expected = [(p.row, pos) for p in pieces for pos in range(p.start, p.end)]
    assert sorted(written) == sorted(expected)


def _plan_in_one_batch(pieces: list[InjectedPiece]) -> InjectionPlan:
    plans = plan_injections(pieces, 1 << 30)
    assert len(plans) == 1
    return plans[0]


def test_injection_plan_merging_ordering_and_windowing() -> None:
    al = np.arange(30, dtype=np.int64)
    # Overlapping rows share one span.
    ov = [InjectedPiece(0, 2, 6, 1, 7, al[:10] * 2), InjectedPiece(1, 0, 4, 1, 7, al[:10] * 2)]
    p = _plan_in_one_batch(ov)
    assert (p.mappers, p.sizes) == (((1, (7,)),), (6,))
    assert p.gather is not None
    np.testing.assert_array_equal(p.gather, _ints(0, 1, 2, 3, 2, 3, 4, 5))
    _check_writes(p, ov)

    # Touching pieces merge; gaps split.
    touch = [
        InjectedPiece(0, 0, 3, 1, 7, al),
        InjectedPiece(1, 3, 5, 1, 7, al),
        InjectedPiece(2, 7, 9, 1, 7, al),
    ]
    p = _plan_in_one_batch(touch)
    assert (p.mappers, p.sizes, p.gather) == (((1, (7, 7)),), (5, 2), None)
    _check_writes(p, touch)

    # Orders sources by mapper; keeps different alignments apart; heads share a span.
    by_mapper = [
        InjectedPiece(0, 0, 3, 1, 10, _ints(5, 6, 7, 8)),
        InjectedPiece(1, 0, 2, 2, 20, _ints(0, 0, 1)),
        InjectedPiece(2, 1, 3, 1, 30, _ints(9, 8, 7)),
    ]
    p = _plan_in_one_batch(by_mapper)
    assert (p.mappers, p.sizes, p.gather) == (((1, (10, 30)), (2, (20,))), (3, 2, 2), None)
    _check_writes(p, by_mapper)

    body = _ints(0, 0, 1, 2, 3, 4)
    heads = [
        InjectedPiece(0, 0, 2, 0, 40, np.arange(2)),
        InjectedPiece(0, 2, 5, 1, 10, body),
        InjectedPiece(1, 0, 2, 0, 40, np.arange(2)),
        InjectedPiece(1, 2, 6, 1, 10, body),
    ]
    p = _plan_in_one_batch(heads)
    assert (p.mappers, p.sizes) == (((0, (40,)), (1, (10,))), (2, 4))
    _check_writes(p, heads)

    diff = [
        InjectedPiece(0, 0, 2, 1, 7, _ints(0, 1, 2)),
        InjectedPiece(1, 0, 2, 1, 7, _ints(0, 2, 2)),
    ]
    p = _plan_in_one_batch(diff)
    assert (p.mappers, p.sizes) == (((1, (7, 7)),), (2, 2))
    _check_writes(p, diff)

    # Batching preserves shared sources, slices oversized windows, and respects byte bounds.
    shared = [InjectedPiece(r, 0, 6, 1, s, al) for r, s in ((0, 10), (1, 20), (2, 10), (3, 30))]
    assert [sorted(set(w.rows.tolist())) for w in plan_injections(shared, max_tokens=10)] == [
        [0, 2],
        [1],
        [3],
    ]

    disjoint = [
        InjectedPiece(0, 0, 3, 1, 10, al),
        InjectedPiece(1, 10, 13, 1, 10, al),
        InjectedPiece(2, 0, 4, 1, 20, al),
    ]
    w_disj = plan_injections(disjoint, max_tokens=10)
    assert len(w_disj) == 1
    _check_writes(w_disj[0], disjoint)

    windows = plan_injections(
        [InjectedPiece(0, 0, 10, 1, 7, al), InjectedPiece(1, 0, 10, 1, 7, al)], max_tokens=4
    )
    assert len(windows) == 3
    covered = {
        (int(r), int(pos)) for w in windows for r, pos in zip(w.rows, w.written, strict=True)
    }
    assert all(sum(w.sizes) <= 4 for w in windows)
    assert covered == {(r, pos) for r in (0, 1) for pos in range(10)}

    dense = [InjectedPiece(r, 0, 4, 1, s, al) for r, s in ((0, 10), (1, 20), (2, 30))]
    by_bytes = plan_injections(
        dense, max_tokens=100, max_bytes=1000, source_bytes={10: 150, 20: 150, 30: 150}
    )
    assert [sorted(set(w.rows.tolist())) for w in by_bytes] == [[0], [1], [2]]


def _source(tokens: int, device: torch.device = CUDA) -> SequenceKV:
    size = (2, tokens, 2, 128)
    return SequenceKV(torch.randn(size, device=device), torch.randn(size, device=device))


def test_cpu_injection_capture_and_own_kv_checks() -> None:
    src = _source(10, torch.device("cpu"))
    for length in (0, 11):
        with pytest.raises(ValueError, match="can't inject"):
            Injection(src, IdentityMapper(), length, np.arange(length))
    with pytest.raises(ValueError, match="can't capture"):
        Capture(0)
    runner = cast(
        DenseRunner,
        SimpleNamespace(
            model=SimpleNamespace(shape=SimpleNamespace(moe=True)), max_forward_tokens=4
        ),
    )
    with pytest.raises(ValueError, match="at least one token"):
        DenseRunner.own_kv(runner, [])
    with pytest.raises(ValueError, match="exceed the MoE workspace"):
        DenseRunner.own_kv(runner, [1] * 5)


@pytest.fixture
def served(checkpoint: Path) -> Iterator[tuple[Engine, DenseRunner]]:
    runner = DenseRunner(checkpoint, CUDA, pages=64, cuda_graphs=False)
    engine = Engine(runner, context_length=2048)
    yield engine, runner
    if not engine.poisoned:
        engine.close()


def _assert_step_fails(engine: Engine, message: str) -> None:
    def finish() -> None:
        while engine.has_work():
            engine.step()

    with pytest.raises(Exception) as info:  # noqa: PT011
        finish()
    chain: list[str] = []
    err: BaseException | None = info.value
    while err is not None:
        chain.append(str(err))
        err = err.__cause__ or err.__context__
    assert any(message in text for text in chain), chain


class _Float32Mapper:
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
        base = IdentityMapper().prepare(sources, indices, positions, ranges=ranges)

        class _F32:
            def layer(
                self, layer: int
            ) -> tuple[BFloat16[Tensor, "token head dim"], BFloat16[Tensor, "token head dim"]]:
                k, v = base.layer(layer)
                return k.float(), v.float()

        return _F32()


@pytest.mark.gpu
def test_gpu_runner_registration_and_validation(served: tuple[Engine, DenseRunner]) -> None:
    engine, runner = served
    started = engine.submit(random_prompt(100), sampling_params=greedy(5))
    engine.step()
    with pytest.raises(RuntimeError, match="already started"):
        runner.inject(started.request_id, injection(_source(100), 50))
    with pytest.raises(RuntimeError, match="already started"):
        runner.capture(started.request_id, 50)
    waiting = engine.submit(random_prompt(100, seed=2), sampling_params=greedy(5))
    runner.capture(waiting.request_id, 50)
    with pytest.raises(RuntimeError, match="already registered"):
        runner.capture(waiting.request_id, 50)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("whole", "samples after an injected token"),
        ("past_capture", "shorter than its capture"),
        ("f32", "mapped layer 0"),
    ],
)
def test_gpu_runner_step_rejections(
    served: tuple[Engine, DenseRunner], mode: str, message: str
) -> None:
    engine, runner = served
    req = engine.submit(random_prompt(100), sampling_params=greedy(5))
    if mode == "whole":
        runner.inject(req.request_id, injection(_source(100), 100))
    elif mode == "past_capture":
        runner.capture(req.request_id, 150)
    else:
        runner.inject(req.request_id, injection(_source(100), 50, _Float32Mapper()))
    _assert_step_fails(engine, message)
