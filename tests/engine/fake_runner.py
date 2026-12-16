import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from resin import BatchPlan, CacheGroupLayout, CacheLayout, ForwardOutput, RunnerConfig
from resin.backend.sampling import format_output, prompt_scores
from torch import Tensor

from kvrelay.engine.dense.cache import PAGE_TOKENS, HostPages
from kvrelay.engine.dense.runner import Capture, Injection
from kvrelay.engine.relay import Ticket
from kvrelay.kvcache import RoPE, SequenceKV
from kvrelay.models import ModelShape
from kvrelay.routes import Route

# CPU DenseRunner stand-in: hashes each position's KV history so page/namespace bugs surface.

VOCAB = 512
_WORD = (1 << 64) - 1


# 52-bit hashes stay exact inside float64 tensors.
def mix(*values: int) -> int:
    x = 0x9E3779B97F4A7C15
    for value in values:
        x = ((x ^ (value & _WORD)) * 0xBF58476D1CE4E5B9) & _WORD
        x ^= x >> 31
    return x & ((1 << 52) - 1)


def _kv(values: Sequence[int]) -> SequenceKV:
    tensor = torch.tensor(values, dtype=torch.float64).reshape(1, len(values), 1, 1)
    return SequenceKV.from_features(tensor)


def _values(kv: SequenceKV) -> list[int]:
    return [int(v) for v in kv.keys[0, :, 0, 0].tolist()]


def states(values: Sequence[int], state: int = 0) -> list[int]:
    out: list[int] = []
    for value in values:
        state = mix(state, value)
        out.append(state)
    return out


class _Layers:
    def __init__(self, values: Tensor) -> None:
        self.values = values

    def layer(self, layer: int) -> tuple[Tensor, Tensor]:
        return self.values, self.values


@dataclass(frozen=True)
class HashMapper:
    salt: int

    @property
    def shapes(self) -> None:
        return None

    def map(self, value: int) -> int:
        return mix(self.salt, value)

    def prepare(
        self,
        sources: Sequence[SequenceKV],
        indices: Sequence[Tensor],
        positions: Sequence[Tensor],
        *,
        ranges: Sequence[tuple[int, int] | None] | None = None,
    ) -> _Layers:
        mapped = [
            self.map(int(value))
            for source, index in zip(sources, indices, strict=True)
            for value in source.keys[0, index, 0, 0].tolist()
        ]
        return _Layers(torch.tensor(mapped, dtype=torch.float64).reshape(-1, 1, 1))


@dataclass
class _Mapped:
    values: list[int]


@dataclass(frozen=True)
class _Model:
    shape: ModelShape


def _shape(vocab: int) -> ModelShape:
    return ModelShape(
        layers=1,
        heads=1,
        kv_heads=1,
        head_dim=1,
        hidden=1,
        intermediate=1,
        vocab=vocab,
        rms_eps=1e-6,
        rope=RoPE(1e4),
        qk_norm=False,
        tied_embeddings=True,
    )


class FakeRunner:
    def __init__(
        self,
        seed: int,
        *,
        pages: int = 256,
        chunk_tokens: int = 512,
        max_batch_size: int = 64,
        context_length: int = 4096,
        vocab: int = VOCAB,
    ) -> None:
        self.seed = seed
        self.device = torch.device("cpu")
        self.model = _Model(_shape(vocab))
        self.max_batch_size, self.context_length = max_batch_size, context_length
        self.prefill_chunk_size = chunk_tokens
        self.max_forward_tokens = max(chunk_tokens, max_batch_size)
        self.cache_layout = CacheLayout(
            parent_capacity=pages, groups=[CacheGroupLayout(PAGE_TOKENS)]
        )
        self.runner_config = RunnerConfig(
            max_batch_tokens=chunk_tokens,
            prefill_chunk_size=chunk_tokens,
            continuation_prefill=True,
            cache_layout=self.cache_layout,
            mixed_phases=True,
        )
        self._slots = np.zeros((pages + 1) * PAGE_TOKENS, dtype=np.int64)
        self._injections: dict[int, Injection | _Mapped] = {}
        self._injected: dict[int, list[int]] = {}
        self._captures: dict[int, Capture] = {}
        self._started: set[int] = set()
        self._held: dict[int, int] = {}
        self.computed: dict[int, int] = {}
        self.injected: dict[int, int] = {}
        self.retractions = 0
        self.step_stats: dict[str, int] = {}

    def pop_injected(self) -> list[int]:
        return []

    def pop_prefill_progress(self) -> dict[int, int]:
        return {}

    def bind_resources(self, binding: object) -> None:
        pass

    def value(self, state: int, token: int, position: int) -> int:
        return mix(self.seed, state, token, position)

    def next_token(self, state: int) -> int:
        return mix(self.seed, state, 7) % self.model.shape.vocab

    def logits(self, states: Tensor) -> Tensor:
        vocab = torch.arange(1, self.model.shape.vocab + 1, dtype=torch.float64)
        return ((states.reshape(-1, 1) % 9973) * vocab % 101 / 10).float()

    def extend(self, values: Sequence[int], tokens: Sequence[int]) -> list[int]:
        out = list(values)
        state = states(out)[-1] if out else 0
        for token in tokens:
            out.append(self.value(state, token, len(out)))
            state = mix(state, out[-1])
        return out

    def own_kv(self, tokens: list[int]) -> SequenceKV:
        return _kv(self.extend([], tokens))

    def inject(self, sequence_id: int, injection: Injection) -> None:
        assert sequence_id not in self._started
        assert sequence_id not in self._injections
        self._injections[sequence_id] = injection

    def capture(self, sequence_id: int, length: int) -> Capture:
        assert sequence_id not in self._started
        assert sequence_id not in self._captures
        capture = Capture(length)
        self._captures[sequence_id] = capture
        return capture

    @property
    def held(self) -> int:
        waiting = sum(capture.length for capture in self._captures.values())
        return waiting + sum(self._held.values())

    def retract(self, sequence_ids: Sequence[int]) -> None:
        for sequence_id in sequence_ids:
            self.retractions += 1
            if (values := self._injected.pop(sequence_id, None)) is not None:
                self._injections[sequence_id] = _Mapped(values)

    def release(self, sequence_ids: Sequence[int]) -> None:
        for sequence_id in sequence_ids:
            self._injections.pop(sequence_id, None)
            self._injected.pop(sequence_id, None)
            self._captures.pop(sequence_id, None)
            self._started.discard(sequence_id)

    def _mapped(self, injection: Injection | _Mapped, position: int) -> int:
        if isinstance(injection, _Mapped):
            return injection.values[position]
        head = injection.head
        if head is not None and position < head.tokens:
            return int(head.keys[0, position, 0, 0])
        index = torch.tensor([int(injection.alignment[position])])
        keys, _ = injection.mapper.prepare([injection.source], [index], [index]).layer(0)
        return int(keys.reshape(-1)[0])

    def forward(self, plan: BatchPlan) -> ForwardOutput:
        host = HostPages.of(plan, self.cache_layout)
        indptr = plan.token_indptr.astype(np.int64)
        hidden = np.zeros(len(plan.token_ids), dtype=np.int64)
        computed = np.zeros(len(plan.token_ids), dtype=bool)
        tokens: list[int] = []
        for row, sequence_id in enumerate(plan.sequence_ids.tolist()):
            self._started.add(sequence_id)
            start, end = int(indptr[row]), int(indptr[row + 1])
            first = int(host.token_positions[start])
            pages = host.page_indices[host.kv_indptr[row] : host.kv_indptr[row + 1]]
            positions = np.arange(first + end - start)
            slots = pages[positions // PAGE_TOKENS] * PAGE_TOKENS + positions % PAGE_TOKENS
            injection = self._injections.get(sequence_id)
            length = injected = 0
            if injection is not None:
                length = (
                    len(injection.values) if isinstance(injection, _Mapped) else injection.length
                )
                injected = int(np.clip(length - first, 0, end - start))
            state = 0
            for value in self._slots[slots[:first]].tolist():
                state = mix(state, value)
            for offset in range(end - start):
                position = first + offset
                if offset < injected:
                    assert injection is not None
                    value = self._mapped(injection, position)
                else:
                    value = self.value(state, int(plan.token_ids[start + offset]), position)
                    computed[start + offset] = True
                self._slots[slots[position]] = value
                state = hidden[start + offset] = mix(state, value)
            self.injected[sequence_id] = self.injected.get(sequence_id, 0) + injected
            self.computed[sequence_id] = self.computed.get(sequence_id, 0) + end - start - injected
            if plan.sampling_mask[row] and injected == end - start:
                raise RuntimeError("a request samples after an injected token")
            tokens.append(self.next_token(state))
            if injection is not None and first + end - start >= length:
                del self._injections[sequence_id]
                self._injected[sequence_id] = self._slots[slots[:length]].tolist()
            capture = self._captures.get(sequence_id)
            if capture is not None and first + end - start >= capture.length:
                capture.kv = _kv(self._slots[slots[: capture.length]].tolist())
                self._held[id(capture.kv)] = capture.length
                weakref.finalize(capture.kv, self._held.pop, id(capture.kv))
                del self._captures[sequence_id]
        scores = None
        if plan.needs_prompt_logprobs:
            if not computed[plan.prompt_score_indices.astype(np.int64)].all():
                raise RuntimeError("a prompt score was requested at an injected position")
            scores = prompt_scores(plan, torch.tensor(hidden, dtype=torch.float64), self.logits)
        last = torch.tensor(hidden[indptr[1:] - 1], dtype=torch.float64)
        sampled = torch.tensor(tokens, dtype=torch.int64)
        return format_output(self.logits(last), sampled, plan, prompt_logprobs=scores)


def prompt_values(
    ticket: Ticket,
    source: FakeRunner | None,
    target: FakeRunner,
    mapper: HashMapper | None = None,
    carried: SequenceKV | None = None,
) -> list[int]:
    prompt: list[int] = ticket.prompt
    if ticket.route != Route.TRANSFER:
        runner = source if ticket.route == Route.SOURCE else target
        assert runner is not None
        return runner.extend([], prompt)
    assert mapper is not None
    length = len(prompt) - 1 if ticket.transfer_length is None else ticket.transfer_length
    aligned = ticket.aligned
    if aligned is None:
        source_tokens, head, indices = prompt[:length], 0, list(range(length))
    else:
        source_tokens = aligned.source[: aligned.ncaptured_tokens]
        head, indices = aligned.head, list(aligned.indices)
    carried_source = carried or ticket.carried
    if carried_source is not None:
        source_values = _values(carried_source.load(torch.device("cpu")))
    else:
        assert source is not None
        source_values = source.extend([], source_tokens)
    values = target.extend([], prompt[:head])
    values += [mapper.map(source_values[i]) for i in indices]
    return target.extend(values, prompt[length:])


def expected(ticket: Ticket, values: list[int], runner: FakeRunner) -> list[int]:
    generated: list[int] = []
    for _ in range(ticket.sampling.max_output_tokens or 0):
        generated.append(runner.next_token(states(values)[-1]))
        values = runner.extend(values, generated[-1:])
    return generated


def expected_scores(ticket: Ticket, values: list[int], runner: FakeRunner) -> list[float]:
    after = torch.tensor(states(values), dtype=torch.float64)
    logprobs = torch.log_softmax(runner.logits(after), dim=-1)
    rows = enumerate(ticket.targets or [])
    return [float(logprobs[position - 1, token]) for position, row in rows for token in row]


def scores(ticket: Ticket) -> list[float]:
    assert ticket.lease is not None
    rows = ticket.lease.prompt_logprobs or []
    return [value for row in rows if row is not None for _, value in row.target_logprobs]


def correct(
    ticket: Ticket,
    source: FakeRunner | None,
    target: FakeRunner,
    mapper: HashMapper | None = None,
    carried: SequenceKV | None = None,
) -> bool:
    runner = source if ticket.route == Route.SOURCE else target
    assert runner is not None
    values = prompt_values(ticket, source, target, mapper, carried)
    if ticket.targets is not None:
        return np.allclose(scores(ticket), expected_scores(ticket, values, runner), atol=1e-5)
    return ticket.tokens == expected(ticket, values, runner)


class FakeEngine:
    def __init__(self) -> None:
        self.leases: list[SimpleNamespace] = []

    def __enter__(self) -> "FakeEngine":
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def submit(self, token_ids: list[int], **_: Any) -> SimpleNamespace:
        lease = SimpleNamespace(request_id=len(self.leases), done=False, cached_tokens=0)
        self.leases.append(lease)
        return lease

    def step(self) -> list[Any]:
        return []

    @property
    def overlap_stats(self) -> tuple[int, int]:
        return (0, 0)

    def has_work(self) -> bool:
        return False

    def cancel(self, request: Any, /) -> bool:
        return False

    def clear_prefix_cache(self) -> None:
        pass

    def metrics_snapshot(self) -> None:
        return None
