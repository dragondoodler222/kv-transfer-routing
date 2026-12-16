# Resin runner for Qwen3 and Qwen3-MoE with KV injection, capture, and CUDA graphs.
# Sync points: eager/piecewise reads, GraphDecodeAttention.plan wait, and `_local` H2D copies.
import gc
import warnings
import weakref
from collections.abc import Callable, Container, Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import torch
from jaxtyping import Float, Int
from resin import (
    BatchPhase,
    BatchPlan,
    CacheGroupLayout,
    CacheLayout,
    ForwardOutput,
    RunnerConfig,
)
from resin.backend.cuda.completion import (
    CudaContinuation,
    DeviceAcceptance,
    DeviceCompletion,
    GraphDeviceFeedback,
)
from resin.backend.cuda.graphs import (
    CudaGraphMode,
    CudaGraphStep,
    GraphShape,
    resolve_decode_graph_shapes,
)
from resin.backend.cuda.metrics import observe_execution
from resin.backend.cuda.runner import CudaRunner
from resin.backend.cuda.runner import capture_sampling_inputs as _capture_sampling  # pyright: ignore[reportUnknownVariableType]
from resin.backend.cuda.runner import pad_sampling_inputs as _pad_sampling  # pyright: ignore[reportUnknownVariableType]
from resin.backend.cuda.sampling import FusedSampler
from resin.backend.cuda.scoring import format_output, prompt_scores, score_completion
from resin.backend.cuda.staging import TensorStager
from resin.backend.sampling import PromptScores
from torch import Tensor

from kvrelay.engine.dense.attention import FlashInferAttention, GraphDecodeAttention
from kvrelay.engine.dense.cache import (
    PAGE_TOKENS,
    HostPages,
    PagedKVArena,
    StepPages,
    pages_needed,
    token_page_offsets,
)
from kvrelay.engine.dense.model import Attend, DenseModel, PiecewiseGraphs, dense_attention
from kvrelay.kvcache import SequenceKV
from kvrelay.mappers import IdentityMapper, KVMapper, MappedLayerStream, join

_capture_sampling_inputs = cast(Callable[[int, int], dict[str, object]], _capture_sampling)
_pad_sampling_inputs = cast(
    Callable[[FusedSampler, BatchPlan, int, int], dict[str, object]], _pad_sampling
)

# Pass-through mapper for native heads and prefixes reloaded after retraction.
_IDENTITY_MAPPER = IdentityMapper()

CHUNK_TOKENS = 8192
GRAPH_BATCH_SIZES = (
    1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128,
    160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024,
)  # fmt: skip
# Token-count buckets for piecewise CUDA graphs. Larger steps run eagerly.
# Includes buckets just above 512 and 1024 so mixed steps (prefill + active decodes) avoid
# padding up by ~50% to the next coarse bucket.
PIECEWISE_TOKENS = (
    8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 576, 768, 1024, 1088, 1152, 1536, 2048,
)  # fmt: skip
# Injection maps and writes source K/V in sub-batches under both limits. For dense sources the
# byte limit binds first. It keeps an 8k-token prompt in one sub-batch within
# `mapping_scratch_bytes`.
MAX_INJECT_BATCH_TOKENS = 32768
MAX_INJECT_BATCH_BYTES = 1024 * 1024**2
# Keep the inject stream 2 layers ahead of forward (matches paired RoPE chunks) without stalling
# layer 0's launch behind all 64 layers of Python dispatch.
_INJECT_LOOKAHEAD = 2


def graph_rows(max_batch_size: int) -> list[int]:
    return [size for size in GRAPH_BATCH_SIZES if size < max_batch_size] + [max_batch_size]


def piecewise_buckets(max_tokens: int) -> list[int]:
    buckets = [size for size in PIECEWISE_TOKENS if size <= max_tokens]
    return buckets if buckets else [max_tokens]


# Room for a full prefill chunk alongside max_batch_size concurrent decodes in one mixed step.
# Must match memory.shared_runners' MoE workspace bound.
def forward_tokens(chunk_tokens: int, max_batch_size: int) -> int:
    return chunk_tokens + max_batch_size


# Holds `source` alive. Optional `head` fills positions [0, head.tokens) verbatim before mapping.
@dataclass(frozen=True, slots=True)
class Injection:
    source: SequenceKV
    mapper: KVMapper
    length: int
    alignment: npt.NDArray[np.int64]
    head: SequenceKV | None = None

    def __post_init__(self) -> None:
        if self.length <= 0:
            raise ValueError(f"can't inject {self.length} tokens")
        if len(self.alignment) != self.length:
            raise ValueError(f"{len(self.alignment)} aligned positions for {self.length}")
        if self.alignment.min() < 0 or self.alignment.max() >= self.source.tokens:
            raise ValueError(f"can't inject from outside the source's {self.source.tokens} tokens")
        if self.head is not None and self.head.tokens >= self.length:
            raise ValueError("an injection's head must leave positions to map")


@dataclass
class Capture:
    length: int
    kv: SequenceKV | None = None

    def __post_init__(self) -> None:
        if self.length <= 0:
            raise ValueError(f"can't capture {self.length} tokens")


class DenseRunner(CudaRunner):
    def __init__(
        self,
        path: Path,
        device: torch.device,
        *,
        pages: int,
        chunk_tokens: int = CHUNK_TOKENS,
        max_batch_size: int = 1024,
        context_length: int = 32768,
        cuda_graphs: bool = True,
    ) -> None:
        super().__init__(
            device=device,
            label="dense",
            kv_cache_dtype="bfloat16",
            cuda_graph_prefill="disabled",
            cuda_graph_decode="full" if cuda_graphs else "disabled",
        )
        self.max_batch_size = max_batch_size
        self.context_length = context_length
        self.max_forward_tokens = forward_tokens(chunk_tokens, max_batch_size)
        self.model = DenseModel.load(path, self.device, self.max_forward_tokens)
        self.kernels = self.model.kernels
        if self.device.type == "cuda":
            # Free unfused checkpoint blocks before KV arena alloc to avoid OOM retries.
            torch.cuda.empty_cache()
        shape = self.model.shape
        self.cache_layout = CacheLayout(
            parent_capacity=pages, groups=[CacheGroupLayout(PAGE_TOKENS)]
        )
        self.prefill_chunk_size = chunk_tokens
        self.runner_config = RunnerConfig(
            max_batch_tokens=self.max_forward_tokens,
            prefill_chunk_size=chunk_tokens,
            continuation_prefill=True,
            cache_layout=self.cache_layout,
            mixed_phases=True,
        )
        self._kv = PagedKVArena(shape, self.cache_layout, self.device)
        self._configure_cache_binding(self._kv.binding)
        self._attention = FlashInferAttention(shape, self.device, kernels=self.kernels.attention)
        # Dedicated stream and per-layer events so mapped KV injection overlaps with the forward
        # pass on mixed steps: layer i's attention waits on `_inject_events[i]` before reading KV.
        self._inject_stream = torch.cuda.Stream(device=self.device)
        self._inject_events = [torch.cuda.Event() for _ in range(shape.layers)]
        # Safe to reuse pinned buffers without sync: staging steps read output back before return.
        self._stager = TensorStager(self.device)
        # Pruned after the step syncs so multi-batch injection keys don't linger in `_stager`.
        self._extra_inject_stager_keys: list[str] = []
        self._injections: dict[int, Injection] = {}
        # Completed injections stay tracked until release so `retract` can swap prefixes to host.
        self._injected: dict[int, CompletedInjection] = {}
        self._recently_injected: list[int] = []
        self._step_prefill_progress: dict[int, int] = {}
        self._captures: dict[int, Capture] = {}
        # Device copies cached weakly by original SequenceKV.
        self._moved: weakref.WeakKeyDictionary[SequenceKV, SequenceKV] = weakref.WeakKeyDictionary()
        self._started: set[int] = set()
        self.retractions = 0
        self.step_stats: dict[str, int] = {
            "decode_steps": 0,
            "mixed_steps": 0,
            "prefill_only_steps": 0,
            "decode_tokens": 0,
            "prefill_tokens": 0,
            "mixed_decode_tokens": 0,
            "mixed_prefill_tokens": 0,
            "injected_tokens": 0,
        }
        # All decode graphs share one fp32 logits buffer (stream-ordered replays never overlap).
        self._graph_attention: dict[GraphShape, GraphDecodeAttention] = {}
        self._graph_logits: dict[GraphShape, Tensor] = {}
        self._piecewise: PiecewiseGraphs | None = None
        self._decode_logits = (
            torch.empty((max_batch_size, shape.vocab), dtype=torch.float32, device=self.device)
            if cuda_graphs
            else None
        )
        self._continuation = CudaContinuation()
        shapes = self._graph_shapes() if cuda_graphs else ()
        mode = CudaGraphMode(shapes, self._decode_graph, self._decode_capture_inputs)
        self._configure_cuda_graphs({"decode": mode})
        if cuda_graphs:
            # Collect and pause GC during capture: finalizing an earlier runner issues CUDA teardown
            # calls that invalidate an active capture.
            gc.collect()
            gc.disable()
            try:
                self.capture_cuda_graphs()
                self._piecewise = PiecewiseGraphs(
                    self.model,
                    piecewise_buckets(self.max_forward_tokens),
                    self.device,
                    capture=self._capture_graph,
                )
            finally:
                gc.enable()
            torch.cuda.empty_cache()

    # Every graph this runner records allocates from Resin's pool, shared with Resin's decode
    # graphs. Without that pool each graph would get a private one.
    @contextmanager
    def _capture_graph(
        self, graph: torch.cuda.CUDAGraph, stream: torch.cuda.Stream
    ) -> Generator[None]:
        pool = self._cuda_graph_pool()
        if pool is None:
            raise RuntimeError("Resin has no CUDA graph pool to capture into")
        with torch.cuda.graph(graph, pool=pool, stream=stream):
            yield

    def close_cuda_graphs(self) -> None:
        if self._piecewise is not None:
            torch.cuda.synchronize(self.device)
            self._piecewise.close()
            self._piecewise = None
        super().close_cuda_graphs()

    def inject(self, sequence_id: int, injection: Injection) -> None:
        self._check_unstarted(sequence_id, self._injections)
        self._injections[sequence_id] = injection

    def capture(self, sequence_id: int, length: int) -> Capture:
        self._check_unstarted(sequence_id, self._captures)
        capture = Capture(length)
        self._captures[sequence_id] = capture
        return capture

    # Computes KV outside Resin steps with cacheless attention (ordered on current stream).
    def own_kv(self, tokens: list[int]) -> SequenceKV:
        if not tokens:
            raise ValueError("own_kv needs at least one token")
        if self.model.shape.moe and len(tokens) > self.max_forward_tokens:
            raise ValueError(
                f"{len(tokens)} tokens exceed the MoE workspace's {self.max_forward_tokens}"
            )
        keys: list[Tensor] = []
        values: list[Tensor] = []

        # Clone K/V out of the fused qkv projection so queries can be freed.
        def attend(layer: int, queries: Tensor, layer_keys: Tensor, layer_values: Tensor) -> Tensor:
            keys.append(layer_keys.clone())
            values.append(layer_values.clone())
            return dense_attention(queries, layer_keys, layer_values, causal=True)

        with self._cuda_failure, torch.inference_mode():
            ids = torch.tensor(tokens, dtype=torch.long, device=self.device)
            positions = torch.arange(len(tokens), dtype=torch.int32, device=self.device)
            self.model(ids, positions, attend)
        return SequenceKV(torch.stack(keys), torch.stack(values))

    def _check_unstarted(self, sequence_id: int, registered: Container[int]) -> None:
        if sequence_id in self._started:
            raise RuntimeError(f"request {sequence_id} already started")
        if sequence_id in registered:
            raise RuntimeError(f"request {sequence_id} is already registered")

    # Resin is about to free these pages for later replay, so swap finished injected prefixes to
    # pinned host RAM asynchronously and re-register them for replay.
    def retract(self, sequence_ids: Sequence[int]) -> None:
        self._continuation.drain()
        self.retractions += len(sequence_ids)
        shape = self.model.shape
        with self._cuda_failure, torch.inference_mode():
            for sequence_id in sequence_ids:
                done = self._injected.pop(sequence_id, None)
                if done is None:
                    continue
                warnings.warn("swapping mapped prefixes to the host", stacklevel=2)
                page, offset = token_page_offsets(done.pages, done.length)
                size = (shape.layers, done.length, shape.kv_heads, shape.head_dim)
                saved = SequenceKV(
                    torch.empty(size, dtype=torch.bfloat16, pin_memory=True),
                    torch.empty(size, dtype=torch.bfloat16, pin_memory=True),
                )
                # Copy per layer to bound gather temporaries; page reuse and reads serialize on
                # this stream, and PyTorch pins host memory until async copies finish.
                for layer in range(shape.layers):
                    saved.keys[layer].copy_(self._kv.keys[layer, page, offset], non_blocking=True)
                    saved.values[layer].copy_(
                        self._kv.values[layer, page, offset], non_blocking=True
                    )
                self._injections[sequence_id] = Injection(
                    saved, _IDENTITY_MAPPER, done.length, np.arange(done.length)
                )

    def release(self, sequence_ids: Sequence[int]) -> None:
        self._continuation.drain()
        for sequence_id in sequence_ids:
            self._injections.pop(sequence_id, None)
            self._injected.pop(sequence_id, None)
            self._captures.pop(sequence_id, None)
            self._started.discard(sequence_id)

    @observe_execution
    def forward(self, plan: BatchPlan) -> ForwardOutput:
        with self._cuda_failure, torch.inference_mode():
            self._continuation.drain()
            output = self._launch(plan)
            return output.result() if isinstance(output, DeviceCompletion) else output

    def _launch(self, plan: BatchPlan) -> DeviceCompletion | ForwardOutput:
        if (
            plan.phase == BatchPhase.DECODE
            and self._graph_attention
            and not plan.needs_prompt_logprobs
        ):
            host = HostPages.of(plan, self.cache_layout)
            rows = len(host.last_page_lengths)
            width = int(np.diff(host.kv_indptr).max())
            shape = self._decode_graph_for(rows, width)
            if shape is not None:
                return self._launch_decode(plan, shape, None, host)
        self._started.update(plan.sequence_ids.tolist())
        lengths = np.diff(plan.token_indptr).astype(np.int64)
        injected, finished = self._injected_counts(plan, lengths)
        counts = lengths - injected
        if np.any(plan.sampling_mask & (counts == 0)):
            raise RuntimeError("a request samples after an injected token")
        self._record_step(plan, counts, injected)
        host = HostPages.of(plan, self.cache_layout, counts)
        try:
            return self._eager(plan, host, injected, finished)
        finally:
            self._prune_inject_stager()

    def _record_step(
        self,
        plan: BatchPlan,
        counts: npt.NDArray[np.int64],
        injected: npt.NDArray[np.int64],
    ) -> None:
        stats = self.step_stats
        if plan.phase == BatchPhase.DECODE:
            stats["decode_steps"] += 1
            stats["decode_tokens"] += int(counts.sum())
            return
        decoding = plan.context_lengths >= plan.prefill_lengths
        decode_tokens = int(counts[decoding].sum())
        prefill_tokens = int(counts[~decoding].sum())
        if decode_tokens > 0:
            stats["mixed_steps"] += 1
            stats["mixed_decode_tokens"] += decode_tokens
            stats["mixed_prefill_tokens"] += prefill_tokens
        else:
            stats["prefill_only_steps"] += 1
        stats["decode_tokens"] += decode_tokens
        stats["prefill_tokens"] += prefill_tokens
        stats["injected_tokens"] += int(injected.sum())
        for row, is_decoding in enumerate(decoding.tolist()):
            if not is_decoding and counts[row] > 0:
                seq = int(plan.sequence_ids[row])
                self._step_prefill_progress[seq] = self._step_prefill_progress.get(seq, 0) + int(
                    counts[row]
                )

    def pop_injected(self) -> list[int]:
        if not self._recently_injected:
            return []
        done, self._recently_injected = self._recently_injected, []
        return done

    def pop_prefill_progress(self) -> dict[int, int]:
        if not self._step_prefill_progress:
            return {}
        progress, self._step_prefill_progress = self._step_prefill_progress, {}
        return progress

    def _prune_inject_stager(self) -> None:
        for key in self._extra_inject_stager_keys:
            self._stager.host_tensors.pop(key, None)
        self._extra_inject_stager_keys.clear()

    def _eager(
        self,
        plan: BatchPlan,
        host: HostPages,
        injected: npt.NDArray[np.int64],
        finished: list[int],
    ) -> ForwardOutput:
        computed = host.plan_indices(plan.token_indptr)
        has_injected = bool(injected.any())
        pipeline_inject = has_injected and len(computed) > 0
        pages = StepPages.of(host, self._stager)
        if not pipeline_inject:
            if has_injected:
                self._inject(plan, pages, injected)
            self._finish_injections(plan, host, pages, finished)
        hidden = None
        if len(computed):
            self._attention.plan(pages)
            tokens = self._stager.device("token_ids", plan.token_ids[computed], torch.long)
            inject_ctx = (
                self._pipelined_inject(plan, pages, injected)
                if pipeline_inject
                else nullcontext(None)
            )
            use_piecewise = (
                self._piecewise is not None and len(computed) <= self._piecewise.max_tokens
            )
            with inject_ctx as enqueue_layer:
                out = self._piecewise.attended[: len(computed)] if use_piecewise else None  # type: ignore[union-attr]
                attend = self._attention.attend(self._kv, pages, out=out)
                if enqueue_layer is not None:
                    attend = self._wait_for_layer_injection(attend, enqueue_layer)
                if use_piecewise:
                    assert self._piecewise is not None
                    hidden = self._piecewise.forward(tokens, pages.positions, attend)
                    if self._metrics is not None:
                        self._metrics.graph("piecewise")
                else:
                    hidden = self.model(tokens, pages.positions, attend)
            if pipeline_inject:
                self._finish_injections(plan, host, pages, finished)
        scores = self._prompt_scores(plan, hidden, computed) if plan.needs_prompt_logprobs else None
        if self._captures:
            self._fill_captures(plan, host, pages)

        rows = plan.num_sequences
        computing, last = host.last_computed()
        last_logits = None
        if hidden is not None:
            last_logits = self.model.logits(hidden[self._stager.device("last", last, torch.long)])
        if last_logits is not None and len(computing) == rows:
            logits = last_logits
        else:
            # Rows that computed nothing this step (all injected) get zero logits.
            logits = torch.zeros(
                rows, self.model.shape.vocab, dtype=torch.float32, device=self.device
            )
            if last_logits is not None:
                logits[self._stager.device("computing", computing, torch.long)] = last_logits
        sampled = self._sampler(logits, plan)
        return format_output(logits, sampled, plan, prompt_logprobs=scores)

    def _graph_shapes(self) -> tuple[GraphShape, ...]:
        width = pages_needed(self.context_length)
        return resolve_decode_graph_shapes(
            [(size, width) for size in graph_rows(self.max_batch_size)],
            policy=self.cuda_graph_decode,
            width=width,
            speculative=False,
            max_batch_size=self.max_batch_size,
        )

    # Captured decode graph with fixed tensor addresses whose outputs overwrite on each replay.
    def _decode_graph(self, shape: GraphShape) -> CudaGraphStep:
        rows, width = shape
        attention = GraphDecodeAttention(
            self.model.shape,
            rows,
            width,
            self._attention.workspace,
            self.device,
            kernels=self.kernels.attention,
        )
        self._graph_attention[shape] = attention
        tokens = torch.zeros(rows, dtype=torch.long, device=self.device)
        sampled = torch.zeros(rows, dtype=torch.long, device=self.device)
        sampling = self._sampler.empty(rows, self.device)
        assert self._decode_logits is not None
        logits = self._decode_logits[:rows]
        self._graph_logits[shape] = logits

        def launch() -> None:
            hidden = self.model(tokens, attention.positions, attention.attend(self._kv))
            self.model.logits(hidden, out=logits)
            self._sampler.sample_tensors(logits, sampling, out=sampled)

        # Attention page tables are copied by GraphDecodeAttention.plan, not via graph inputs.
        inputs: dict[str, Tensor] = {"token_ids": tokens, "positions": attention.positions}
        inputs.update(self._sampler.graph_inputs(sampling))
        return CudaGraphStep(inputs=inputs, output=sampled, launch=launch)

    def _decode_capture_inputs(self, shape: GraphShape) -> dict[str, object]:
        rows = shape[0]
        zeros = (0,) * rows
        inputs: dict[str, object] = {"token_ids": zeros, "positions": zeros}
        inputs.update(_capture_sampling_inputs(rows, self.model.shape.vocab))
        return inputs

    @observe_execution
    def enqueue(
        self, plan: BatchPlan, *, feedback: object = None
    ) -> DeviceCompletion | ForwardOutput:
        if feedback is not None:
            if not isinstance(feedback, GraphDeviceFeedback):
                raise TypeError("a decode continuation needs graph feedback")
            self._continuation.resume(plan.sequence_ids.tolist(), feedback.continuation)
            with self._cuda_failure, torch.inference_mode():
                host = HostPages.of(plan, self.cache_layout)
                return self._launch_decode(plan, feedback.continuation.shape, feedback, host)
        if plan.phase != BatchPhase.DECODE or plan.needs_prompt_logprobs:
            return self.forward(plan)
        self._continuation.drain()
        with self._cuda_failure, torch.inference_mode():
            return self._launch(plan)

    def _decode_graph_for(self, rows: int, width: int) -> GraphShape | None:
        self._check_cuda_graphs()
        return self._select_cuda_graph(
            "decode", match=lambda candidate: candidate[0] >= rows and candidate[1] >= width
        )

    def _launch_decode(
        self,
        plan: BatchPlan,
        shape: GraphShape,
        feedback: GraphDeviceFeedback | None,
        host: HostPages,
    ) -> DeviceCompletion:
        rows = len(host.last_page_lengths)
        self.step_stats["decode_steps"] += 1
        self.step_stats["decode_tokens"] += rows
        padding = shape[0] - rows
        inputs: dict[str, object] = {}
        if feedback is None:
            inputs["token_ids"] = np.pad(plan.token_ids.astype(np.int64), (0, padding))
        else:
            inputs["token_ids"] = feedback.token_ids
        inputs["positions"] = np.pad(host.token_positions, (0, padding))
        self._graph_attention[shape].plan(host)
        vocab = self.model.shape.vocab
        inputs.update(_pad_sampling_inputs(self._sampler, plan, vocab, padding))
        sampled = self._run_cuda_graph("decode", shape, inputs)
        return finish_decode_graph(
            plan,
            shape,
            host,
            sampled,
            self._graph_attention[shape].positions.long(),
            self._graph_logits[shape],
            feedback,
            self._continuation,
            self.device,
        )

    # Records CUDA stream events for Resin metrics without syncing. Exceptions skip the end mark.
    @contextmanager
    def _phase(self, name: str, *, overlapped: bool = False) -> Generator[None]:
        timing = self._eager_phase_timing(name, overlapped=overlapped)
        if timing is not None:
            timing.mark(0)
        yield
        if timing is not None:
            timing.mark(1)

    def _prompt_scores(
        self, plan: BatchPlan, hidden: Tensor | None, computed: npt.NDArray[np.int64]
    ) -> PromptScores | None:
        if not np.isin(plan.prompt_score_indices, computed).all():
            raise RuntimeError("a prompt score was requested at an injected position")
        assert hidden is not None
        if len(computed) == len(plan.token_ids):
            return prompt_scores(plan, hidden, self.model.logits)
        # Scatter computed hidden states. Injected slots stay uninitialized and unscored.
        size = (len(plan.token_ids), self.model.shape.hidden)
        full = torch.empty(size, dtype=hidden.dtype, device=self.device)
        full[self._stager.device("computed", computed, torch.long)] = hidden
        return prompt_scores(plan, full, self.model.logits)

    def _injected_counts(
        self, plan: BatchPlan, lengths: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.int64], list[int]]:
        counts = np.zeros(len(lengths), dtype=np.int64)
        finished: list[int] = []
        contexts = plan.context_lengths.astype(np.int64)
        for row, sequence_id in enumerate(plan.sequence_ids.tolist()):
            injection = self._injections.get(sequence_id)
            if injection is None:
                done = self._injected.get(sequence_id)
                if done is not None and contexts[row] < done.length:
                    raise RuntimeError(f"request {sequence_id} replayed after its injection")
                continue
            counts[row] = np.clip(injection.length - contexts[row], 0, lengths[row])
            if contexts[row] + lengths[row] >= injection.length:
                finished.append(sequence_id)
        return counts, finished

    # Blocking H2D/P2P copy cached weakly per source SequenceKV.
    def _local(self, source: SequenceKV) -> SequenceKV:
        if source.keys.device == self.device:
            return source
        moved = self._moved.get(source)
        if moved is not None:
            return moved
        phase = "reload" if source.keys.device.type == "cpu" else "copy"
        with self._phase(phase):
            keys = source.keys.to(self.device)
            values = keys if source.values is source.keys else source.values.to(self.device)
        moved = SequenceKV(keys, values)
        self._moved[source] = moved
        return moved

    # Copy compact int64 page ids (a view would pin the step's table) and release source refs.
    def _finish_injections(
        self, plan: BatchPlan, host: HostPages, pages: StepPages, finished: list[int]
    ) -> None:
        if not finished:
            return
        rows = {sequence_id: row for row, sequence_id in enumerate(plan.sequence_ids.tolist())}
        for sequence_id in finished:
            length = self._injections.pop(sequence_id).length
            start = int(host.kv_indptr[rows[sequence_id]])
            prefix = pages.tables.page_indices[start : start + pages_needed(length)].long()
            self._injected[sequence_id] = CompletedInjection(length, prefix)
            self._recently_injected.append(sequence_id)

    def _wait_for_layer_injection(
        self, attend: Attend, enqueue_layer: Callable[[int], None]
    ) -> Attend:
        events = self._inject_events
        device = self.device
        num_layers = self.model.shape.layers

        def waiting(layer: int, queries: Tensor, keys: Tensor, values: Tensor) -> Tensor:
            ahead = layer + _INJECT_LOOKAHEAD
            if ahead < num_layers:
                enqueue_layer(ahead)
            torch.cuda.current_stream(device).wait_event(events[layer])
            return attend(layer, queries, keys, values)

        return waiting

    def _collect_injections(
        self, plan: BatchPlan, injected: npt.NDArray[np.int64]
    ) -> tuple[dict[int, KVMapper], dict[int, SequenceKV], list["InjectedPiece"]]:
        rows: list[int] = np.flatnonzero(injected).tolist()
        contexts: list[int] = plan.context_lengths.tolist()
        sequence_ids: list[int] = plan.sequence_ids.tolist()
        # Keep mapper/source objects alive for the id()-keyed InjectionPlan.
        mappers: dict[int, KVMapper] = {}
        sources: dict[int, SequenceKV] = {}
        pieces: list[InjectedPiece] = []

        def add_piece(
            row: int,
            start: int,
            end: int,
            mapper: KVMapper,
            raw_source: SequenceKV,
            alignment: npt.NDArray[np.int64],
        ) -> None:
            local = self._local(raw_source)
            mappers[id(mapper)] = mapper
            sources[id(local)] = local
            pieces.append(InjectedPiece(row, start, end, id(mapper), id(local), alignment))

        for row in rows:
            injection = self._injections[sequence_ids[row]]
            start = contexts[row]
            end = contexts[row] + int(injected[row])
            head = 0 if injection.head is None else injection.head.tokens
            if start < head:
                assert injection.head is not None
                add_piece(
                    row, start, min(end, head), _IDENTITY_MAPPER, injection.head, np.arange(head)
                )
            if end > head:
                add_piece(
                    row,
                    max(start, head),
                    end,
                    injection.mapper,
                    injection.source,
                    injection.alignment,
                )
        return mappers, sources, pieces

    def _prepare_inject_batch(
        self,
        batch_index: int,
        planned: "InjectionPlan",
        pages: StepPages,
        mappers: Mapping[int, KVMapper],
        sources: Mapping[int, SequenceKV],
        record_event: Callable[[int], None] | None = None,
    ) -> Callable[[int], None]:
        shape = self.model.shape

        def stage_batch(name: str, values: npt.NDArray[np.int64], dtype: torch.dtype) -> Tensor:
            key = name if batch_index == 0 else f"{name}_{batch_index}"
            if batch_index > 0:
                self._extra_inject_stager_keys.append(key)
            return self._stager.device(key, values, dtype)

        # Distinct stager keys per sub-batch prevent overwriting in-flight async H2D copies.
        sizes = list(planned.sizes)
        targets = torch.split(
            stage_batch("mapped_positions", planned.positions, torch.int32),
            sizes,
        )
        indices = torch.split(
            stage_batch("mapped_sources", planned.indices, torch.long),
            sizes,
        )
        host_ranges: list[tuple[int, int] | None] = []
        offset = 0
        for size in sizes:
            host_ranges.append(_contiguous_range(planned.indices[offset : offset + size]))
            offset += size
        prepared: list[MappedLayerStream] = []
        first = 0
        for mapper_key, span_sources in planned.mappers:
            taken = slice(first, first + len(span_sources))
            objects = [sources[key] for key in span_sources]
            mapper = mappers[mapper_key]
            prepared.append(
                mapper.prepare(objects, indices[taken], targets[taken], ranges=host_ranges[taken])
            )
            first += len(span_sources)
        index = (
            None
            if planned.gather is None
            else stage_batch("mapped_gather", planned.gather, torch.long)
        )
        rows_tensor = stage_batch("injected_rows", planned.rows, torch.int32)
        positions_tensor = stage_batch("injected_positions", planned.written, torch.int32)
        expected = (len(rows_tensor), shape.kv_heads, shape.head_dim)

        def emit_layer(layer: int) -> None:
            key_parts: list[Tensor] = []
            value_parts: list[Tensor] = []
            for layers in prepared:
                layer_keys, layer_values = layers.layer(layer)
                key_parts.append(layer_keys)
                value_parts.append(layer_values)
            keys = join(key_parts)
            values = join(value_parts)
            if index is not None:
                keys = keys[index]
                values = values[index]
            for tensor in (keys, values):
                if tensor.shape != expected or tensor.dtype != torch.bfloat16:
                    raise RuntimeError(f"mapped layer {layer} is {tensor.dtype} {tensor.shape}")
            self._kv.append(layer, pages.tables, rows_tensor, positions_tensor, keys, values)
            if record_event is not None:
                record_event(layer)

        return emit_layer

    @contextmanager
    def _pipelined_inject(
        self,
        plan: BatchPlan,
        pages: StepPages,
        injected: npt.NDArray[np.int64],
    ) -> Generator[Callable[[int], None] | None]:
        mappers, sources, pieces = self._collect_injections(plan, injected)
        if not pieces:
            yield None
            return
        stream = self._inject_stream
        events = self._inject_events
        # Wait for prior main-stream work (page-table copies and any reused KV pages) before
        # writing, and keep source caches and page tables alive until the inject stream ends.
        stream.wait_stream(torch.cuda.current_stream(self.device))
        for source in sources.values():
            source.keys.record_stream(stream)
            source.values.record_stream(stream)
        pages.tables.kv_indptr.record_stream(stream)
        pages.tables.page_indices.record_stream(stream)
        pages.tables.last_page_lengths.record_stream(stream)
        plans = _batch_injections(sources, pieces)
        num_layers = self.model.shape.layers
        timing = None
        try:
            with torch.cuda.stream(stream):
                timing = self._eager_phase_timing("inject", overlapped=True)
                if timing is not None:
                    timing.mark(0)
                last_batch = len(plans) - 1
                for batch_index, planned in enumerate(plans[:-1]):
                    self._inject_batch(batch_index, planned, pages, mappers, sources)
                emit_last = self._prepare_inject_batch(
                    last_batch,
                    plans[last_batch],
                    pages,
                    mappers,
                    sources,
                    record_event=lambda layer: events[layer].record(stream),
                )
                for layer in range(min(_INJECT_LOOKAHEAD, num_layers)):
                    emit_last(layer)

            def enqueue_layer(layer: int) -> None:
                with torch.cuda.stream(stream):
                    emit_last(layer)

            yield enqueue_layer
            if timing is not None:
                with torch.cuda.stream(stream):
                    timing.mark(1)
        finally:
            # Always join the inject stream before returning so staged host buffers and
            # KV pages are safe to reuse or inspect even if inject or forward raises.
            torch.cuda.current_stream(self.device).wait_stream(stream)

    def _inject(
        self,
        plan: BatchPlan,
        pages: StepPages,
        injected: npt.NDArray[np.int64],
    ) -> None:
        mappers, sources, pieces = self._collect_injections(plan, injected)
        if not pieces:
            return
        # Start "inject" phase after `_local` so phase intervals stay disjoint.
        with self._phase("inject"):
            for batch_index, planned in enumerate(_batch_injections(sources, pieces)):
                self._inject_batch(batch_index, planned, pages, mappers, sources)

    # Writes every layer of one sub-batch. Returning drops its mapped layers before the next.
    def _inject_batch(
        self,
        batch_index: int,
        planned: "InjectionPlan",
        pages: StepPages,
        mappers: Mapping[int, KVMapper],
        sources: Mapping[int, SequenceKV],
    ) -> None:
        emit = self._prepare_inject_batch(batch_index, planned, pages, mappers, sources)
        for layer in range(self.model.shape.layers):
            emit(layer)

    # Reading from pages also captures positions restored from the prefix cache.
    def _fill_captures(self, plan: BatchPlan, host: HostPages, pages: StepPages) -> None:
        ends = plan.context_lengths.astype(np.int64) + np.diff(plan.token_indptr)
        ready: list[tuple[int, int, Capture]] = []
        for row, sequence_id in enumerate(plan.sequence_ids.tolist()):
            capture = self._captures.get(sequence_id)
            if capture is None or ends[row] < capture.length:
                if capture is not None and plan.sampling_mask[row]:
                    raise RuntimeError(f"request {sequence_id} is shorter than its capture")
                continue
            ready.append((row, sequence_id, capture))
        if not ready:
            return
        with self._phase("capture"):
            for row, sequence_id, capture in ready:
                start, end = int(host.kv_indptr[row]), int(host.kv_indptr[row + 1])
                row_pages = pages.tables.page_indices[start:end].long()
                page, offset = token_page_offsets(row_pages, capture.length)
                capture.kv = SequenceKV(
                    self._kv.keys[:, page, offset], self._kv.values[:, page, offset]
                )
                del self._captures[sequence_id]


@dataclass(frozen=True, slots=True, eq=False)
class InjectedPiece:
    row: int
    start: int
    end: int
    mapper: int
    source: int
    alignment: npt.NDArray[np.int64]


# Deduplicated host injection plan (`gather` is None when written order matches mapped order).
@dataclass(frozen=True, slots=True, eq=False)
class InjectionPlan:
    mappers: tuple[tuple[int, tuple[int, ...]], ...]
    sizes: tuple[int, ...]
    positions: npt.NDArray[np.int64]
    indices: npt.NDArray[np.int64]
    gather: npt.NDArray[np.int64] | None
    rows: npt.NDArray[np.int64]
    written: npt.NDArray[np.int64]


def _contiguous_range(values: npt.NDArray[np.int64]) -> tuple[int, int] | None:
    n = len(values)
    if n == 0:
        return (0, 0)
    lo = int(values[0])
    if int(values[-1]) - lo != n - 1:
        return None
    if n > 2 and not bool(np.all(np.diff(values) == 1)):
        return None
    return (lo, lo + n)


def _source_bytes_per_token(source: SequenceKV) -> int:
    if source.tokens == 0:
        return 0
    return source.nbytes // source.tokens


def _merge_spans(pieces: Sequence[InjectedPiece]) -> list["InjectionSpan"]:
    groups: list[list[InjectedPiece]] = []
    by_pair: dict[tuple[int, int], list[list[InjectedPiece]]] = {}
    for piece in pieces:
        candidates = by_pair.setdefault((piece.mapper, piece.source), [])
        matched = next(
            (
                g
                for g in candidates
                if g[0].alignment is piece.alignment
                or np.array_equal(g[0].alignment, piece.alignment)
            ),
            None,
        )
        if matched is None:
            new_group: list[InjectedPiece] = []
            candidates.append(new_group)
            groups.append(new_group)
            matched = new_group
        matched.append(piece)
    spans: list[InjectionSpan] = []
    for group in groups:
        first = group[0]
        span: InjectionSpan | None = None
        for piece in sorted(group, key=lambda p: p.start):
            if span is None or piece.start > span.high:
                span = InjectionSpan(
                    first.mapper, first.source, first.alignment, piece.start, piece.end
                )
                spans.append(span)
            span.high = max(span.high, piece.end)
            span.pieces.append(piece)
    return spans


def _slice_span(span: "InjectionSpan", limit: int) -> list["InjectionSpan"]:
    if span.high - span.low <= limit:
        return [span]
    sliced: list[InjectionSpan] = []
    for lo in range(span.low, span.high, limit):
        hi = min(lo + limit, span.high)
        clipped = [
            InjectedPiece(p.row, max(p.start, lo), min(p.end, hi), p.mapper, p.source, p.alignment)
            for p in span.pieces
            if p.start < hi and p.end > lo
        ]
        sliced.append(InjectionSpan(span.mapper, span.source, span.alignment, lo, hi, clipped))
    return sliced


def _plan_spans(spans: Sequence["InjectionSpan"]) -> InjectionPlan:
    by_mapper: dict[int, list[InjectionSpan]] = {}
    for span in spans:
        by_mapper.setdefault(span.mapper, []).append(span)
    mapped: list[npt.NDArray[np.int64]] = []
    indices: list[npt.NDArray[np.int64]] = []
    gather: list[npt.NDArray[np.int64]] = []
    rows: list[npt.NDArray[np.int64]] = []
    written: list[npt.NDArray[np.int64]] = []
    mappers: list[tuple[int, tuple[int, ...]]] = []
    offset = 0
    for mapper, mapper_spans in by_mapper.items():
        mappers.append((mapper, tuple(span.source for span in mapper_spans)))
        for span in mapper_spans:
            positions = np.arange(span.low, span.high)
            mapped.append(positions)
            indices.append(span.alignment[positions])
            for piece in span.pieces:
                piece_positions = np.arange(piece.start, piece.end)
                gather.append(offset + piece_positions - span.low)
                rows.append(np.full(len(piece_positions), piece.row))
                written.append(piece_positions)
            offset += len(positions)
    order = np.concatenate(gather)
    return InjectionPlan(
        mappers=tuple(mappers),
        sizes=tuple(len(positions) for positions in mapped),
        positions=np.concatenate(mapped),
        indices=np.concatenate(indices),
        gather=None if np.array_equal(order, np.arange(offset)) else order,
        rows=np.concatenate(rows),
        written=np.concatenate(written),
    )


# Splits a step's injections into sub-batches under the token and byte caps.
def _batch_injections(
    sources: Mapping[int, SequenceKV], pieces: Sequence["InjectedPiece"]
) -> list["InjectionPlan"]:
    source_bytes = {key: _source_bytes_per_token(source) for key, source in sources.items()}
    return plan_injections(
        pieces, MAX_INJECT_BATCH_TOKENS, max_bytes=MAX_INJECT_BATCH_BYTES, source_bytes=source_bytes
    )


def plan_injections(
    pieces: Sequence[InjectedPiece],
    max_tokens: int,
    *,
    max_bytes: int | None = None,
    source_bytes: dict[int, int] | None = None,
) -> list[InjectionPlan]:
    batches: list[list[InjectionSpan]] = []
    current: list[InjectionSpan] = []
    current_tokens = 0
    current_bytes = 0
    for span in _merge_spans(pieces):
        bpt = 0 if source_bytes is None else source_bytes.get(span.source, 0)
        limit = max_tokens
        if max_bytes is not None and bpt > 0:
            limit = min(max_tokens, max(1, max_bytes // bpt))
        for sub in _slice_span(span, limit):
            tokens = sub.high - sub.low
            nbytes = tokens * bpt
            if current and (
                current_tokens + tokens > max_tokens
                or (max_bytes is not None and current_bytes + nbytes > max_bytes)
            ):
                batches.append(current)
                current = []
                current_tokens = 0
                current_bytes = 0
            current.append(sub)
            current_tokens += tokens
            current_bytes += nbytes
    if current:
        batches.append(current)
    return [_plan_spans(batch) for batch in batches]


@dataclass(slots=True)
class InjectionSpan:
    mapper: int
    source: int
    alignment: npt.NDArray[np.int64]
    low: int
    high: int
    pieces: list[InjectedPiece] = field(default_factory=list[InjectedPiece])


@dataclass(frozen=True, slots=True)
class CompletedInjection:
    length: int
    pages: Tensor


def finish_decode_graph(
    plan: BatchPlan,
    shape: GraphShape,
    host: HostPages,
    sampled: Int[Tensor, " batch"],
    positions: Int[Tensor, " batch"],
    logits: Float[Tensor, "batch vocab"],
    feedback: GraphDeviceFeedback | None,
    continuation: CudaContinuation,
    device: torch.device,
) -> DeviceCompletion:
    state = (
        feedback.continuation
        if feedback is not None
        else continuation.begin(plan.sequence_ids.tolist(), shape, {})
    )
    # Clone sampled/positions for feedback (next replay overwrites graph buffers).
    accepted = DeviceAcceptance(
        sampled[:, None],
        torch.zeros_like(positions),
        torch.ones_like(positions, dtype=torch.int32),
        positions,
        0,
    )
    completion = DeviceCompletion.from_acceptance(  # pyright: ignore[reportUnknownMemberType]
        accepted,
        feedback=GraphDeviceFeedback(sampled.clone(), positions + 1, state),
        rows=len(host.last_page_lengths),
        device=device,
        plan=plan,
        scores=score_completion(logits, accepted, plan),
    )
    if np.any(host.token_positions + 2 > shape[1] * PAGE_TOKENS):
        completion.feedback = None
        continuation.drain(state)
    return completion
