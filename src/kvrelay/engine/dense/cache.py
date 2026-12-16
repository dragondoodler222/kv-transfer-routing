# Paged KV cache storage and page-table helpers for FlashInfer attention.
# Each layer holds fixed-size pages of `PAGE_TOKENS` tokens in `[layer, page, slot, kv_head, dim]`
# layout (FlashInfer's NHD format). Page 0 is reserved as Resin's null page, read and written only
# by padding rows during CUDA-graph decode steps.
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from flashinfer import append_paged_kv_cache
from jaxtyping import BFloat16, Int
from resin import BatchPlan, CacheLayout
from resin.backend.cuda.staging import TensorStager
from resin.backend.plans import PagedCachePlan
from resin.backend.resources import CachePoolBinding
from torch import Tensor

from kvrelay.models import ModelShape

PAGE_TOKENS = 64


# Ceiling division: number of `PAGE_TOKENS`-sized pages required to store `tokens` tokens.
def pages_needed[T: (int, npt.NDArray[np.int64])](tokens: T) -> T:
    return -(-tokens // PAGE_TOKENS)


# Maps token positions `0..length-1` to `(page_id, slot_offset)` pairs within a sequence's pages.
def token_page_offsets(
    pages: Int[Tensor, " page"], length: int
) -> tuple[Int[Tensor, " token"], Int[Tensor, " token"]]:
    positions = torch.arange(length, device=pages.device)
    return pages[positions // PAGE_TOKENS], positions % PAGE_TOKENS


class PagedKVArena:
    def __init__(self, shape: ModelShape, layout: CacheLayout, device: torch.device) -> None:
        self.binding = CachePoolBinding(layout, resource="KV")
        # Pages 1..parent_capacity follow null page 0.
        pages = layout.parent_capacity + 1
        size = (shape.layers, pages, PAGE_TOKENS, shape.kv_heads, shape.head_dim)
        self.keys: BFloat16[Tensor, "layer page slot kv_head dim"] = torch.zeros(
            size, dtype=torch.bfloat16, device=device
        )
        self.values: BFloat16[Tensor, "layer page slot kv_head dim"] = torch.zeros(
            size, dtype=torch.bfloat16, device=device
        )

    def append(
        self,
        layer: int,
        tables: "PageTables",
        rows: Int[Tensor, " token"],
        positions: Int[Tensor, " token"],
        keys: BFloat16[Tensor, "token kv_head dim"],
        values: BFloat16[Tensor, "token kv_head dim"],
    ) -> None:
        append_paged_kv_cache(
            keys,
            values,
            rows,
            positions,
            (self.keys[layer], self.values[layer]),
            tables.page_indices,
            tables.kv_indptr,
            tables.last_page_lengths,
        )


@dataclass(frozen=True, slots=True)
class PageTables:
    kv_indptr: Int[Tensor, " row_bound"]
    page_indices: Int[Tensor, " page"]
    last_page_lengths: Int[Tensor, " row"]


# Host CSR tables trimmed to readable history (decode leases may include future pages).
@dataclass(frozen=True, slots=True)
class HostPages:
    qo_indptr: npt.NDArray[np.int64]
    kv_indptr: npt.NDArray[np.int64]
    page_indices: npt.NDArray[np.int64]
    last_page_lengths: npt.NDArray[np.int64]
    token_rows: npt.NDArray[np.int64]
    token_positions: npt.NDArray[np.int64]

    # `queries` overrides computed trailing token counts when earlier tokens are injected.
    @staticmethod
    def of(
        plan: BatchPlan, layout: CacheLayout, queries: npt.NDArray[np.int64] | None = None
    ) -> "HostPages":
        cache = PagedCachePlan.from_plan(plan, layout)
        (history,) = cache.groups
        batch = cache.batch
        lengths = batch.query_lengths.astype(np.int64)
        ends = batch.context_lengths.astype(np.int64) + lengths
        queries = lengths if queries is None else queries

        block_indptr = history.block_indptr.astype(np.int64)
        leased = np.diff(block_indptr)
        needed = pages_needed(ends)
        if np.any(needed > leased):
            raise ValueError("a row's history exceeds its cache lease")
        if np.array_equal(needed, leased):
            page_indices = history.packed_block_ids
        else:
            entry_rows = np.repeat(np.arange(cache.rows), leased)
            entry_index = np.arange(len(entry_rows)) - block_indptr[entry_rows]
            page_indices = history.packed_block_ids[entry_index < needed[entry_rows]]

        token_rows = np.repeat(np.arange(cache.rows), queries)
        query_indptr = np.concatenate([[0], np.cumsum(queries)])
        token_positions = ends[token_rows] - queries[token_rows]
        token_positions += np.arange(len(token_rows)) - query_indptr[token_rows]
        return HostPages(
            qo_indptr=query_indptr,
            kv_indptr=np.concatenate([[0], np.cumsum(needed)]),
            page_indices=page_indices.astype(np.int64),
            last_page_lengths=(ends - 1) % PAGE_TOKENS + 1,
            token_rows=token_rows,
            token_positions=token_positions,
        )

    # Maps each computed token to its index in the full plan (computed tokens are each row's tail).
    def plan_indices(self, token_indptr: npt.NDArray[np.integer]) -> npt.NDArray[np.int64]:
        shift = token_indptr[1:].astype(np.int64) - self.qo_indptr[1:]
        return shift[self.token_rows] + np.arange(len(self.token_rows))

    def last_computed(self) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        rows = np.flatnonzero(np.diff(self.qo_indptr))
        return rows, self.qo_indptr[1:][rows] - 1

    @staticmethod
    def empty() -> "HostPages":
        none, zero = np.zeros(0, dtype=np.int64), np.zeros(1, dtype=np.int64)
        return HostPages(zero, zero, none, none, none, none)


# Stager reuses pinned host buffers each step while allocating fresh device tensors.
@dataclass(frozen=True, slots=True)
class StepPages:
    host_qo_indptr: Int[Tensor, " row_bound"]
    host_kv_indptr: Int[Tensor, " row_bound"]
    host_last_page_lengths: Int[Tensor, " row"]
    tables: PageTables
    rows: Int[Tensor, " token"]
    positions: Int[Tensor, " token"]

    @staticmethod
    def of(host: HostPages, stager: TensorStager) -> "StepPages":
        kv_indptr = stager.host("kv_indptr", host.kv_indptr, torch.int32)
        last_page_lengths = stager.host("last_page_lengths", host.last_page_lengths, torch.int32)
        device = stager.target_device
        return StepPages(
            host_qo_indptr=stager.host("qo_indptr", host.qo_indptr, torch.int32),
            host_kv_indptr=kv_indptr,
            host_last_page_lengths=last_page_lengths,
            tables=PageTables(
                kv_indptr=kv_indptr.to(device=device, non_blocking=True),
                page_indices=stager.device("page_indices", host.page_indices, torch.int32),
                last_page_lengths=last_page_lengths.to(device=device, non_blocking=True),
            ),
            rows=stager.device("rows", host.token_rows, torch.int32),
            positions=stager.device("positions", host.token_positions, torch.int32),
        )
