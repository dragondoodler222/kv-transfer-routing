# FlashInfer paged attention for dense models:
# - FlashInferAttention runs eager attention for prefill and mixed steps, splitting each batch into
#   decode rows (1 query token), short prefill rows, and optional long-query prefill rows (e.g.
#   Blackwell trtllm-gen) that run concurrently across two CUDA streams when multiple groups exist.
# - GraphDecodeAttention runs pure-decode steps inside captured CUDA graphs.
import numpy as np
import numpy.typing as npt
import torch
from flashinfer import BatchDecodeWithPagedKVCacheWrapper, BatchPrefillWithPagedKVCacheWrapper
from jaxtyping import BFloat16, Float, Int, UInt8
from resin.backend.cuda.staging import TensorStager
from torch import Tensor

from kvrelay.engine.dense.cache import (
    PAGE_TOKENS,
    HostPages,
    PagedKVArena,
    PageTables,
    StepPages,
)
from kvrelay.engine.dense.kernels import (
    ATTENTION_WORKSPACE_BYTES,
    AttentionBackend,
    AttentionKernels,
    KernelDispatch,
)
from kvrelay.engine.dense.model import Attend
from kvrelay.models import ModelShape

type _Selector = slice | Tensor
type _Wrapper = BatchPrefillWithPagedKVCacheWrapper | BatchDecodeWithPagedKVCacheWrapper


# Eager and graph decode must plan alike, or graph replay would attend with other settings.
def plan_decode(
    wrapper: BatchDecodeWithPagedKVCacheWrapper,
    shape: ModelShape,
    kv_indptr: Int[Tensor, " row_bound"],
    page_indices: Int[Tensor, " page"],
    last_page_lengths: Int[Tensor, " row"],
) -> None:
    wrapper.plan(  # pyright: ignore[reportUnknownMemberType]
        kv_indptr,
        page_indices,
        last_page_lengths,
        shape.heads,
        shape.kv_heads,
        shape.head_dim,
        PAGE_TOKENS,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )


class FlashInferAttention:
    def __init__(
        self,
        shape: ModelShape,
        device: torch.device,
        *,
        kernels: AttentionKernels | None = None,
    ) -> None:
        self.shape = shape
        self.kernels = (
            KernelDispatch.for_device(shape, device).attention if kernels is None else kernels
        )
        self._device = device
        # On CUDA, mixed batches overlap their attention splits (e.g. decode vs prefill) across
        # the caller's stream and `_secondary_stream` using `_inputs_ready` / `_secondary_done`.
        cuda = device.type == "cuda"
        self._stager = TensorStager(device) if cuda else None
        self._secondary_stream = torch.cuda.Stream(device=device) if cuda else None
        self._inputs_ready = torch.cuda.Event() if cuda else None
        self._secondary_done = torch.cuda.Event() if cuda else None
        # FlashInfer stores each wrapper's planned schedule and split-KV reduction scratch inside
        # its workspace buffer. Pure-decode CUDA graphs reuse `self.workspace` safely because
        # graph decode steps never overlap with eager or piecewise prefill steps on the GPU.
        self.workspace = torch.empty(ATTENTION_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        self._prefill = BatchPrefillWithPagedKVCacheWrapper(
            self.workspace, "NHD", backend=self.kernels.prefill.value
        )
        # Decode needs its own workspace for two reasons on mixed steps:
        # 1. `plan()` prepares the decode and prefill wrappers once before all layers run, so
        #    sharing a buffer would let the second `plan()` overwrite the first wrapper's metadata.
        # 2. `attend()` runs the decode and prefill wrappers concurrently on two CUDA streams, so
        #    both kernels need independent scratch memory while executing.
        self._decode_workspace = torch.empty(
            ATTENTION_WORKSPACE_BYTES, dtype=torch.uint8, device=device
        )
        self._decode = BatchDecodeWithPagedKVCacheWrapper(
            self._decode_workspace,
            "NHD",
            use_tensor_cores=True,
            backend=self.kernels.decode.value,
        )
        # Optional second prefill backend for sequences with many query tokens (>=
        # `kernels.long_prefill_tokens`, e.g. Blackwell's `trtllm-gen`, which is faster than FA2
        # on long queries). Needs its own workspace for the same plan/concurrency reasons above.
        self._long_prefill_workspace: UInt8[Tensor, " byte"] | None = None
        self._long_prefill: BatchPrefillWithPagedKVCacheWrapper | None = None
        if self.kernels.long_prefill is not None:
            self._long_prefill_workspace = torch.empty(
                ATTENTION_WORKSPACE_BYTES, dtype=torch.uint8, device=device
            )
            self._long_prefill = BatchPrefillWithPagedKVCacheWrapper(
                self._long_prefill_workspace, "NHD", backend=self.kernels.long_prefill.value
            )
        self._active: _Wrapper = self._prefill
        self._splits: list[tuple[_Wrapper, _Selector]] | None = None
        # FlashInfer's cute-dsl decode uses atomic accumulation on some split-KV schedules and
        # only zero-initializes internally when `out=None`.
        self._zero_decode_out = self.kernels.decode == AttentionBackend.CUTE_DSL

    def plan(self, pages: StepPages) -> None:
        self._splits = None
        query_lengths = pages.host_qo_indptr[1:] - pages.host_qo_indptr[:-1]
        is_decode = query_lengths == 1
        if self._long_prefill is not None:
            assert self.kernels.long_prefill_tokens is not None
            is_long_prefill = query_lengths >= self.kernels.long_prefill_tokens
        else:
            is_long_prefill = torch.zeros_like(is_decode)
        is_short_prefill = (query_lengths > 1) & ~is_long_prefill

        groups: list[tuple[_Wrapper, Tensor]] = [
            (self._decode, is_decode),
            (self._prefill, is_short_prefill),
        ]
        if self._long_prefill is not None:
            groups.append((self._long_prefill, is_long_prefill))

        for wrapper, mask in groups:
            if bool(mask.all()):
                self._plan_wrapper(
                    wrapper,
                    pages.host_qo_indptr,
                    pages.host_kv_indptr,
                    pages.tables.page_indices,
                    pages.host_last_page_lengths,
                )
                self._active = wrapper
                return

        splits: list[tuple[_Wrapper, _Selector]] = []
        for wrapper, mask in groups:
            if not bool(mask.any()):
                continue
            rows = torch.nonzero(mask, as_tuple=False).flatten()
            qo_indptr, kv_indptr, page_indices, last_page_lengths, selector = _subset_tables(
                pages, query_lengths, rows, self._device, self._stager, len(splits)
            )
            self._plan_wrapper(wrapper, qo_indptr, kv_indptr, page_indices, last_page_lengths)
            splits.append((wrapper, selector))

        total_tokens = int(pages.host_qo_indptr[-1])
        if len(splits) == 1 and splits[0][1] == slice(0, total_tokens):
            self._active = splits[0][0]
            return
        self._splits = splits

    def _plan_wrapper(
        self,
        wrapper: _Wrapper,
        qo_indptr: Tensor,
        kv_indptr: Tensor,
        page_indices: Tensor,
        last_page_lengths: Tensor,
    ) -> None:
        if isinstance(wrapper, BatchDecodeWithPagedKVCacheWrapper):
            plan_decode(wrapper, self.shape, kv_indptr, page_indices, last_page_lengths)
            return
        shape = self.shape
        wrapper.plan(  # pyright: ignore[reportUnknownMemberType]
            qo_indptr,
            kv_indptr,
            page_indices,
            last_page_lengths,
            shape.heads,
            shape.kv_heads,
            shape.head_dim,
            PAGE_TOKENS,
            causal=True,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )

    def attend(
        self,
        arena: PagedKVArena,
        pages: StepPages,
        *,
        out: BFloat16[Tensor, "token head dim"] | None = None,
    ) -> Attend:
        if self._splits is None:
            return _paged(
                self._active,
                arena,
                pages.tables,
                pages.rows,
                pages.positions,
                out=out,
                zero_out=self._zero_decode_out and self._active is self._decode,
            )
        splits = self._splits

        def run_split(
            wrapper: _Wrapper,
            selector: _Selector,
            queries: Tensor,
            kv: tuple[Tensor, Tensor],
            result: Tensor,
        ) -> None:
            if isinstance(selector, slice):
                target = result[selector]
                if self._zero_decode_out and wrapper is self._decode:
                    target.zero_()
                wrapper.run(  # pyright: ignore[reportUnknownMemberType]
                    queries[selector], kv, out=target
                )
            else:
                result[selector] = wrapper.run(  # pyright: ignore[reportUnknownMemberType]
                    queries[selector], kv
                )

        if self._secondary_stream is not None and len(splits) > 1:
            secondary_stream = self._secondary_stream
            inputs_ready = self._inputs_ready
            secondary_done = self._secondary_done
            assert inputs_ready is not None
            assert secondary_done is not None

            # Append KV on the main stream first, then fan out: remaining splits (prefill) run on
            # `secondary_stream` while split 0 (decode) runs on `main_stream`. Each split owns its
            # own workspace and disjoint rows of `result`, so both can share the GPU concurrently.
            def attend_overlapped(
                layer: int, queries: Tensor, keys: Tensor, values: Tensor
            ) -> Tensor:
                arena.append(layer, pages.tables, pages.rows, pages.positions, keys, values)
                kv = (arena.keys[layer], arena.values[layer])
                result = torch.empty_like(queries) if out is None else out
                main_stream = torch.cuda.current_stream(self._device)
                inputs_ready.record(main_stream)
                queries.record_stream(secondary_stream)
                result.record_stream(secondary_stream)
                secondary_stream.wait_event(inputs_ready)
                with torch.cuda.stream(secondary_stream):
                    for wrapper, selector in splits[1:]:
                        if isinstance(selector, Tensor):
                            selector.record_stream(secondary_stream)
                        run_split(wrapper, selector, queries, kv, result)
                    secondary_done.record(secondary_stream)
                try:
                    run_split(splits[0][0], splits[0][1], queries, kv, result)
                finally:
                    main_stream.wait_event(secondary_done)
                return result

            return attend_overlapped

        def attend(layer: int, queries: Tensor, keys: Tensor, values: Tensor) -> Tensor:
            arena.append(layer, pages.tables, pages.rows, pages.positions, keys, values)
            kv = (arena.keys[layer], arena.values[layer])
            result = torch.empty_like(queries) if out is None else out
            for wrapper, selector in splits:
                run_split(wrapper, selector, queries, kv, result)
            return result

        return attend


# Graph-safe decode attention. Padding rows read and write only slot 0 of null page 0.
# Replanned before every replay for real lengths so split-KV fills the GPU. Replanning is
# graph-safe because FlashInfer's graph-mode planner fixes the CTA grid and workspace offsets
# from `rows` alone and only rewrites device schedule buffers via cudaMemcpyAsync.
# Only the active kv_indptr[-1] page_indices entries are copied each step (stale tail is unread).
class GraphDecodeAttention:
    def __init__(
        self,
        shape: ModelShape,
        rows: int,
        width: int,
        workspace: UInt8[Tensor, " byte"],
        device: torch.device,
        *,
        kernels: AttentionKernels | None = None,
        backend: str | None = None,
    ) -> None:
        self.shape, self.rows, self.width = shape, rows, width
        attn = KernelDispatch.for_device(shape, device).attention if kernels is None else kernels

        def zeros(size: int) -> Tensor:
            return torch.zeros(size, dtype=torch.int32, device=device)

        self.tables = PageTables(zeros(rows + 1), zeros(rows * width), zeros(rows))
        self.positions = zeros(rows)
        self._token_rows = torch.arange(rows, dtype=torch.int32, device=device)
        self._wrapper = BatchDecodeWithPagedKVCacheWrapper(
            workspace,
            "NHD",
            use_cuda_graph=True,
            use_tensor_cores=True,
            paged_kv_indptr_buffer=self.tables.kv_indptr,
            paged_kv_indices_buffer=self.tables.page_indices,
            paged_kv_last_page_len_buffer=self.tables.last_page_lengths,
            backend=attn.decode.value if backend is None else backend,
        )
        self._device = device
        with torch.inference_mode(False):
            self._host_kv_indptr = torch.empty(rows + 1, dtype=torch.int32, pin_memory=True)
            self._host_last_page_lengths = torch.empty(rows, dtype=torch.int32, pin_memory=True)
            self._host_page_indices = torch.empty(rows * width, dtype=torch.int32, pin_memory=True)
        self._planned = torch.cuda.Event()
        # FlashInfer requires a plan before graph capture (capture runs on padding rows).
        self.plan(HostPages.empty())

    # Under Resin overlap, host plans step N+1 while step N may still be queued: device buffer
    # copies serialize on the replay stream, while pinned host staging tables wait on `_planned`
    # from step N's plan before being overwritten.
    def plan(self, host: HostPages) -> None:
        pages = padded_pages(host, self.rows, self.width)
        self._planned.synchronize()
        np.copyto(self._host_kv_indptr.numpy(), pages["kv_indptr"], casting="unsafe")
        lengths = pages["last_page_lengths"]
        np.copyto(self._host_last_page_lengths.numpy(), lengths, casting="unsafe")
        used = len(pages["page_indices"])
        staged = self._host_page_indices[:used]
        np.copyto(staged.numpy(), pages["page_indices"], casting="unsafe")
        # Copy into the graph's fixed buffer address in place.
        indices = self.tables.page_indices[:used]
        indices.copy_(staged, non_blocking=True)
        # Pass device `indices` (FlashInfer's own buffer) so plan() skips a blocking host copy.
        plan_decode(
            self._wrapper, self.shape, self._host_kv_indptr, indices, self._host_last_page_lengths
        )
        self._planned.record(torch.cuda.current_stream(self._device))

    def attend(self, arena: PagedKVArena) -> Attend:
        return _paged(self._wrapper, arena, self.tables, self._token_rows, self.positions)

    def run_lse(
        self,
        layer: int,
        arena: PagedKVArena,
        queries: BFloat16[Tensor, "batch head dim"],
        keys: BFloat16[Tensor, "batch kv_head dim"],
        values: BFloat16[Tensor, "batch kv_head dim"],
    ) -> tuple[BFloat16[Tensor, "batch head dim"], Float[Tensor, "batch head"]]:
        arena.append(layer, self.tables, self._token_rows, self.positions, keys, values)
        return self._wrapper.run(  # pyright: ignore[reportUnknownMemberType]
            queries, (arena.keys[layer], arena.values[layer]), return_lse=True
        )


def _paged(
    wrapper: _Wrapper,
    arena: PagedKVArena,
    tables: PageTables,
    rows: Int[Tensor, " token"],
    positions: Int[Tensor, " token"],
    *,
    out: Tensor | None = None,
    zero_out: bool = False,
) -> Attend:
    def attend(layer: int, queries: Tensor, keys: Tensor, values: Tensor) -> Tensor:
        arena.append(layer, tables, rows, positions, keys, values)
        kv = (arena.keys[layer], arena.values[layer])
        if out is not None:
            if zero_out:
                out.zero_()
            return wrapper.run(queries, kv, out=out)  # pyright: ignore[reportUnknownMemberType]
        return wrapper.run(queries, kv)  # pyright: ignore[reportUnknownMemberType]

    return attend


# Pads to `rows` with null page 0 (1 token in slot 0). `page_indices` covers only active entries.
def padded_pages(host: HostPages, rows: int, width: int) -> dict[str, npt.NDArray[np.int64]]:
    padding = rows - len(host.last_page_lengths)
    if padding < 0:
        raise ValueError(f"{len(host.last_page_lengths)} rows exceed a graph of {rows} rows")
    pages = int(host.kv_indptr[-1])
    if pages + padding > rows * width:
        raise ValueError(f"{pages} pages don't fit a graph of {rows} rows of {width}")
    return {
        "kv_indptr": np.concatenate([host.kv_indptr, pages + np.arange(1, padding + 1)]),
        "page_indices": np.pad(host.page_indices, (0, padding)),
        "last_page_lengths": np.pad(host.last_page_lengths, (0, padding), constant_values=1),
    }


# Zero-copy slice views when `row_indices` is contiguous, or gathered CSR tables otherwise.
def _subset_tables(
    pages: StepPages,
    query_lengths: Tensor,
    row_indices: Tensor,
    device: torch.device,
    stager: TensorStager | None = None,
    split_index: int = 0,
) -> tuple[Tensor, Tensor, Tensor, Tensor, _Selector]:
    first = int(row_indices[0])
    last = int(row_indices[-1]) + 1
    if last - first == len(row_indices):
        if first == 0:
            qo_indptr = pages.host_qo_indptr[: last + 1]
            kv_indptr = pages.host_kv_indptr[: last + 1]
        else:
            qo_indptr = pages.host_qo_indptr[first : last + 1] - pages.host_qo_indptr[first]
            kv_indptr = pages.host_kv_indptr[first : last + 1] - pages.host_kv_indptr[first]
        last_page = pages.host_last_page_lengths[first:last]
        p0 = int(pages.host_kv_indptr[first])
        p1 = int(pages.host_kv_indptr[last])
        q0 = int(pages.host_qo_indptr[first])
        q1 = int(pages.host_qo_indptr[last])
        page_slice = pages.tables.page_indices[p0:p1]
        # Blackwell cute-dsl decode requires 16-byte alignment on page_table.
        if page_slice.data_ptr() % 16 != 0:
            page_slice = page_slice.clone()
        return qo_indptr, kv_indptr, page_slice, last_page, slice(q0, q1)
    q_counts = query_lengths[row_indices]
    qo_indptr = torch.zeros(len(row_indices) + 1, dtype=torch.int32)
    torch.cumsum(q_counts, 0, out=qo_indptr[1:])
    kv_starts = pages.host_kv_indptr[row_indices]
    kv_counts = pages.host_kv_indptr[row_indices + 1] - kv_starts
    kv_indptr = torch.zeros(len(row_indices) + 1, dtype=torch.int32)
    torch.cumsum(kv_counts, 0, out=kv_indptr[1:])
    last_page = pages.host_last_page_lengths[row_indices]
    page_ranges = _gather_ranges(kv_starts, kv_counts)
    token_ranges = _gather_ranges(pages.host_qo_indptr[row_indices], q_counts)
    if stager is not None:
        page_pos = stager.device(f"subset_page_{split_index}", page_ranges, torch.long)
        token_pos = stager.device(f"subset_token_{split_index}", token_ranges, torch.long)
    else:
        page_pos = torch.as_tensor(page_ranges, dtype=torch.long).to(device=device)
        token_pos = torch.as_tensor(token_ranges, dtype=torch.long).to(device=device)
    return qo_indptr, kv_indptr, pages.tables.page_indices[page_pos], last_page, token_pos


def _gather_ranges(starts: Tensor, counts: Tensor) -> npt.NDArray[np.int64]:
    starts_np = starts.numpy()
    counts_np = counts.numpy()
    total = int(counts_np.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64)
    offsets = np.cumsum(counts_np) - counts_np
    index = np.arange(total, dtype=np.int64) - np.repeat(offsets, counts_np)
    return np.repeat(starts_np, counts_np) + index
