# Coordinates native, export, and KV-transfer tickets across source and target Resin engines.
import hashlib
import logging
import weakref
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import cached_property
from types import TracebackType
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt
import torch
from resin import Engine, EngineMetrics, RequestLease, SamplingParams, TokenEvent
from resin.protocols import Runner

if TYPE_CHECKING:
    type _Engine = Engine
    type _Event = TokenEvent
else:
    # Private annotations stay relaxed at runtime so unit tests can monkeypatch `Engine`.
    type _Engine = object
    type _Event = object

from kvrelay.alignment import TokenAlignment
from kvrelay.engine import PREFILL
from kvrelay.engine.dense.cache import PAGE_TOKENS
from kvrelay.engine.dense.memory import CAPTURE_TOKENS
from kvrelay.engine.dense.memory import INFLIGHT_STEPS as INFLIGHT_STEPS
from kvrelay.engine.dense.runner import Capture, Injection
from kvrelay.kvcache import CarriedKV, SequenceKV
from kvrelay.mappers import KVMapper
from kvrelay.models import ModelShape
from kvrelay.routes import Route

# Matches Resin's INJECTED_BATCH_MULTIPLIER in planning.rs.
INJECTED_BATCH_MULTIPLIER = 32

RETRACTION_WINDOW = 500
RETRACTION_WARNING = 0.1

logger = logging.getLogger(__name__)

# Matches Resin's Engine limit.
TOP_LOGPROBS = 32

# Bit flag OR'd into computed suffix tokens in a transfer's cache key (above all vocab IDs) so
# mapped prefix pages never collide with natively computed pages at the same position.
COMPUTED = 1 << 31
HEAD_CACHE_LIMIT = 64
NAMESPACE_HISTORY_LIMIT = 64


@runtime_checkable
class ShapedModel(Protocol):
    @property
    def shape(self) -> ModelShape: ...


@runtime_checkable
class RelayRunner(Runner, Protocol):
    @property
    def device(self) -> torch.device: ...

    @property
    def model(self) -> ShapedModel: ...

    @property
    def context_length(self) -> int: ...

    @property
    def max_batch_size(self) -> int: ...

    @property
    def prefill_chunk_size(self) -> int: ...

    @property
    def max_forward_tokens(self) -> int: ...

    def capture(self, sequence_id: int, length: int) -> Capture: ...

    def inject(self, sequence_id: int, injection: Injection) -> None: ...

    def own_kv(self, tokens: list[int]) -> SequenceKV: ...

    @property
    def retractions(self) -> int: ...

    @property
    def step_stats(self) -> dict[str, int]: ...

    # Requests whose mapped prefix finished writing since the last call.
    def pop_injected(self) -> list[int]: ...

    # Prompt tokens computed per request since the last call.
    def pop_prefill_progress(self) -> dict[int, int]: ...


# A single request submitted to Relay for native execution, KV export, or KV transfer.
# Relay mutates the output fields in place as the request runs: it binds `lease`, appends
# generated token IDs to `tokens`, sets `mapped = True` and drops `carried` once a transfer's
# prefix is written into the target cache, and populates `exported` when an export finishes.
@dataclass
class Ticket:
    prompt: list[int]
    route: Route
    sampling: SamplingParams
    targets: list[list[int]] | None = None
    mapper: str | None = None
    transfer_length: int | None = None
    stop: Callable[[list[int]], bool] | None = None
    aligned: TokenAlignment | None = None
    carried: CarriedKV | None = None
    export_length: int | None = None
    cache_salt: str | None = None
    prompt_logprobs_start: int = 0
    lease: RequestLease | None = field(default=None, init=False)
    mapped: bool = field(default=False, init=False)
    done: bool = field(default=False, init=False)
    exported: SequenceKV | None = field(default=None, init=False)
    tokens: list[int] = field(default_factory=list[int], init=False)

    @property
    def prefix_length(self) -> int:
        if self.transfer_length is None:
            return len(self.prompt) - 1
        return self.transfer_length

    @property
    def prefix(self) -> tuple[int, ...]:
        return tuple(self.prompt[: self.prefix_length])

    # Summed logprob of scored target tokens from `start` onward.
    def score(self, start: int = 0) -> float:
        scores = None if self.lease is None else self.lease.prompt_logprobs
        if self.targets is None or scores is None:
            raise RuntimeError("the ticket has no target scores. Was it run with targets?")
        total = 0.0
        for position in scores[start:]:
            if position is None:
                raise RuntimeError("a position after `start` has no target logprob")
            total += position.target_logprobs[0][1]
        return total


# Dual-engine coordinator that schedules requests across source and/or target Resin engines and
# moves captured KV caches between them (source-only, target-only, or co-located pair).
#
# Prefix caches are strictly isolated between native runs and transferred runs, and between
# different mappers and alignments, by assigning each lane its own Resin cache salt.
class Relay:
    def __init__(
        self,
        source: RelayRunner | None,
        target: RelayRunner | None,
        mappers: Mapping[str, KVMapper] | None = None,
    ) -> None:
        if mappers is None:
            mappers = {}
        if source is None and target is None:
            raise ValueError("the relay needs a source or a target")
        if source is not None and source is target:
            raise ValueError("the source and target need separate runners")
        if target is None and mappers:
            raise ValueError("transfers need a target")
        for name, mapper in mappers.items():
            shapes = mapper.shapes
            if shapes is None:
                continue
            fit_source, fit_target = shapes
            assert target is not None
            wrong_target = fit_target != target.model.shape
            wrong_source = source is not None and fit_source != source.model.shape
            if wrong_target or wrong_source:
                raise ValueError(f"mapper {name!r} was fit for another model pair")
        self._mappers = mappers
        self._stack = ExitStack()
        self._sides: dict[Route, EngineSide] = {}
        try:
            for route, runner in ((Route.SOURCE, source), (Route.TARGET, target)):
                if runner is None:
                    continue
                # Match runner limits so every decode batch fits a captured CUDA graph.
                engine = Engine(
                    runner,
                    context_length=runner.context_length,
                    max_running_requests=runner.max_batch_size,
                    max_top_logprobs=TOP_LOGPROBS,
                    prefix_cache=True,
                )
                self._sides[route] = EngineSide(runner, self._stack.enter_context(engine))
        except BaseException:
            self._stack.close()
            raise
        self._tickets: list[Ticket] = []
        self._queued: set[int] = set()
        self._source_lane = PrefixLane(Route.SOURCE, "source")
        self._native_lane = PrefixLane(Route.TARGET, "native")
        self._transfer_lanes: dict[str, PrefixLane] = {}
        self._pending_captures: list[ScheduledRequest] = []
        self._pending_carried: deque[TransferGroup] = deque()
        self._held_capture_tokens = 0
        # Target-side LRU cache of native KV for cross-tokenizer transfer heads.
        self._head_kv_cache: OrderedDict[tuple[int, ...], SequenceKV] = OrderedDict()
        self._step_updates: dict[int, Ticket] = {}
        self._rounds = 0
        # Holds lead-lane priority across steps until pending prefill drains for a large prompt.
        self._reserved_target_lane: PrefixLane | None = None
        self._failed = False
        # Sees each transfer's captured source prompt and cache, on the source's device, before
        # mapping: benchmarks summarize them for routers. Carried caches don't pass through it.
        self.on_source_cache: Callable[[tuple[int, ...], SequenceKV], None] | None = None
        self._window_rounds = 0
        self._window_finished = 0
        self._window_start = self.retractions

    def __enter__(self) -> "Relay":
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        # Don't mask the triggering exception with shutdown errors from a failed Engine.
        try:
            self._stack.close()
        except Exception:
            if kind is None:
                raise

    def submit(self, ticket: Ticket) -> Ticket:
        if self._failed:
            raise RuntimeError("an earlier step failed")
        self.check(ticket)
        if ticket.lease is not None or ticket.done or id(ticket) in self._queued:
            raise ValueError("the ticket was already submitted")
        self._queued.add(id(ticket))
        self._tickets.append(ticket)
        return ticket

    def export(self, prompt: list[int], length: int, cache_salt: str | None = None) -> Ticket:
        return self.submit(_export_ticket(prompt, length, cache_salt))

    # Cancel a queued or running ticket. Active Resin requests cancel eagerly on GPU; queued ones
    # are marked done and skipped lazily as lanes, captures, and carried queues drain.
    def cancel(self, ticket: Ticket) -> bool:
        if ticket.done:
            return False
        for side in self._sides.values():
            for request_id, request in list(side.active.items()):
                if request.ticket is ticket:
                    self._cancel_active(side, request_id, request)
                    return True
        if id(ticket) not in self._queued:
            return False
        self._queued.discard(id(ticket))
        ticket.done = True
        ticket.carried = None
        source = self._sides.get(Route.SOURCE)
        if source is not None:
            for request_id, request in list(source.active.items()):
                if request.abandoned:
                    self._cancel_active(source, request_id, request)
        return True

    def _release_capture(self, request: "ScheduledRequest") -> None:
        request.capture = None
        self._held_capture_tokens -= request.capture_length

    def _drop_pending_capture(self, request: "ScheduledRequest") -> None:
        if request in self._pending_captures:
            self._pending_captures.remove(request)
            if request.capture is not None:
                self._release_capture(request)

    def _cancel_active(
        self, side: "EngineSide", request_id: int, request: "ScheduledRequest"
    ) -> None:
        assert request.lease is not None
        request.cancelled = True
        request.stopped = True
        if not request.lease.done:
            side.engine.cancel(request.lease)
        if request.lease.done:
            del side.active[request_id]
            self._mark_prefilled(side, request, mapped=False)
            self._drop_pending_capture(request)
            request.ticket.done = True
            request.ticket.carried = None

    # Validate every invariant before admission, since mid-step engine failures are hard to
    # recover from and leave the relay unusable.
    def check(self, ticket: Ticket) -> None:
        route = ticket.route
        answers = Route.TARGET if route == Route.TRANSFER else route
        needed = [answers]
        if ticket.carried is not None:
            if route != Route.TRANSFER:
                raise ValueError("only a transfer carries its source's cache")
        elif route == Route.TRANSFER:
            needed.append(Route.SOURCE)
        if ticket.transfer_length is not None and route != Route.TRANSFER:
            raise ValueError("only a transfer maps a prefix")
        if ticket.export_length is not None and route != Route.SOURCE:
            raise ValueError("only a source ticket exports")
        for side in needed:
            if side not in self._sides:
                raise ValueError(f"the relay has no {side} model for {route} tickets")
        if not ticket.prompt:
            raise ValueError("the prompt is empty")
        runner = self._sides[answers].runner
        targets = ticket.targets
        if targets is not None:
            if len(targets) != len(ticket.prompt):
                raise ValueError(f"{len(targets)} target rows for {len(ticket.prompt)} positions")
            if targets[0]:
                raise ValueError("the first prompt position can't be scored")
        vocab = runner.model.shape.vocab
        scored: list[int] = []
        if ticket.targets is not None:
            for row in ticket.targets:
                scored.extend(row)
        if _has_out_of_range_tokens(ticket.prompt + scored, vocab):
            raise ValueError(f"token ids must be in [0, {vocab})")
        new_tokens = ticket.sampling.max_output_tokens
        if new_tokens is None:
            raise ValueError("a ticket must set max_output_tokens")
        sampling = ticket.sampling
        other_scores = sampling.prompt_logprobs or sampling.prompt_top_logprobs > 0
        if new_tokens < 1 and ticket.targets is None and not other_scores:
            raise ValueError("a ticket must generate at least one token or score its prompt")
        if len(ticket.prompt) + new_tokens > runner.context_length:
            raise ValueError(
                f"{len(ticket.prompt)} prompt and {new_tokens} new tokens exceed the"
                f" {runner.context_length}-token context"
            )
        # Target-scored tickets use score_targets_only, which Resin rejects alongside other scores.
        if ticket.targets is not None and other_scores:
            raise ValueError("a ticket with targets can only score its targets")
        if max(sampling.top_logprobs, sampling.prompt_top_logprobs) > TOP_LOGPROBS:
            raise ValueError(f"a ticket may ask for at most {TOP_LOGPROBS} top logprobs")
        if ticket.prompt_logprobs_start < 0 or ticket.prompt_logprobs_start >= len(ticket.prompt):
            raise ValueError("prompt_logprobs_start must be in [0, len(prompt))")
        if ticket.prompt_logprobs_start > 0 and not other_scores:
            raise ValueError(
                "prompt_logprobs_start requires prompt_logprobs or prompt_top_logprobs"
            )
        exported = ticket.export_length
        if exported is not None and not 0 < exported <= len(ticket.prompt):
            raise ValueError("an export must capture part of its prompt")
        if route == Route.TRANSFER:
            self._check_transfer(ticket, other_scores)

    def _check_transfer(self, ticket: Ticket, other_scores: bool) -> None:
        length = ticket.prefix_length
        mapper = None if ticket.mapper is None else self._mappers.get(ticket.mapper)
        if mapper is None:
            raise ValueError(f"unknown mapper {ticket.mapper!r}")
        if not 0 < length < len(ticket.prompt):
            raise ValueError("a transfer must map at least one token and compute one")
        # Scoring position i reads hidden state i - 1. Injected positions produce no hidden states.
        if ticket.targets is not None and any(ticket.targets[: length + 1]):
            raise ValueError("scored positions must come after the transferred prefix")
        if other_scores:
            raise ValueError("a transfer can only score its targets")
        aligned = _resolve_alignment(ticket)
        aligned.check(len(ticket.prompt))
        if aligned.length != length:
            raise ValueError("a transfer needs a source index for each mapped position")
        target = self._sides[Route.TARGET].runner
        if aligned.head > target.max_forward_tokens:
            raise ValueError(
                f"a {aligned.head}-token head exceeds the target's"
                f" {target.max_forward_tokens}-token forward pass"
            )
        carried = ticket.carried
        if carried is not None:
            if carried.tokens < aligned.ncaptured_tokens:
                raise ValueError("a carried source cache must cover the captured prompt")
            # Shape-agnostic mappers pass layers through, so carried KV must match the target.
            shapes = mapper.shapes
            expected = target.model.shape if shapes is None else shapes[0]
            _check_cache_shape(carried.kv_shape, expected, "a carried cache")
            return
        source = self._sides[Route.SOURCE].runner
        if mapper.shapes is None:
            _check_cache_shape(source.model.shape.kv_shape, target.model.shape, "the source cache")
        # Export prefill samples 1 token at the end of the captured prompt.
        if aligned.ncaptured_tokens >= source.context_length:
            raise ValueError("the captured source prompt exceeds the source's context")
        if len(aligned.source) < aligned.ncaptured_tokens:
            raise ValueError("a transfer without carried KV needs the source prompt tokens")
        if _has_out_of_range_tokens(
            aligned.source[: aligned.ncaptured_tokens], source.model.shape.vocab
        ):
            raise ValueError(f"source token ids must be in [0, {source.model.shape.vocab})")

    def run(self, progress: Callable[[], None] | None = None) -> None:
        while self.busy:
            if progress is not None:
                progress()
            self.step()

    def step(self) -> list[Ticket]:
        if self._failed:
            raise RuntimeError("an earlier step failed")
        tickets = self._tickets
        self._tickets = []
        try:
            self._enqueue_tickets(tickets)
            progressed = self._advance()
            self._check_retraction_rate()
        except BaseException:
            self._failed = True
            raise
        # Drop step references so finished tickets and exported KV aren't retained while idle.
        self._step_updates = {}
        return progressed

    @property
    def busy(self) -> bool:
        if self._tickets or self._pending_captures or self._pending_carried:
            return True
        if any(side.engine.has_work() for side in self._sides.values()):
            return True
        return any(lane.pending for lane in self._lanes)

    def clear_prefix_cache(self) -> None:
        for side in self._sides.values():
            side.engine.clear_prefix_cache()
        for lane in self._lanes:
            lane.clear_history()
        self._head_kv_cache.clear()

    def metrics(self) -> dict[Route, EngineMetrics | None]:
        return {route: side.engine.metrics_snapshot() for route, side in self._sides.items()}

    def runtime_stats(self) -> dict[Route, dict[str, Any]]:
        stats: dict[Route, dict[str, Any]] = {}
        for route, side in self._sides.items():
            enqueues, continuations = side.engine.overlap_stats
            stats[route] = {
                "steps": dict(side.runner.step_stats),
                "overlap": {"enqueues": enqueues, "continuations": continuations},
            }
        return stats

    # Running requests retracted by Resin (excludes waiting-only retractions that lose no compute).
    @property
    def retractions(self) -> int:
        return sum(side.runner.retractions for side in self._sides.values())

    @property
    def _lanes(self) -> list["PrefixLane"]:
        return [self._source_lane, self._native_lane, *self._transfer_lanes.values()]

    def _enqueue_tickets(self, tickets: list[Ticket]) -> None:
        sources: list[ScheduledRequest] = []
        groups: dict[object, TransferGroup] = {}
        for ticket in sorted(tickets, key=lambda t: t.prompt):
            if ticket.done:
                continue
            if ticket.route == Route.SOURCE:
                sources.append(ScheduledRequest(ticket))
                continue
            if ticket.route == Route.TARGET:
                self._native_lane.push(ScheduledRequest(ticket))
                continue
            # Carried caches are grouped by object identity so one ticket's cache cannot be freed
            # or recycled by an external caller (e.g. a cluster pool) while another maps from it.
            aligned = _resolve_alignment(ticket)
            carried = None if ticket.carried is None else id(ticket.carried)
            key = (
                ticket.prefix,
                aligned.ncaptured_tokens,
                aligned.captured_digest(),
                aligned.head,
                aligned.indices,
                carried,
                ticket.cache_salt,
            )
            group = groups.get(key)
            if group is None:
                group = TransferGroup(aligned)
                groups[key] = group
            group.tickets.append(ticket)
        for group in groups.values():
            carried = group.tickets[0].carried
            if carried is None:
                captured_prompt = list(group.aligned.source[: group.aligned.ncaptured_tokens])
                export = _export_ticket(
                    captured_prompt, len(captured_prompt), group.tickets[0].cache_salt
                )
                sources.append(ScheduledRequest(export, group))
            else:
                group.carried = carried
                self._pending_carried.append(group)
        for request in sorted(sources, key=lambda r: r.ticket.prompt):
            self._source_lane.push(request)

    def _advance(self) -> list[Ticket]:
        self._step_updates = {}
        submitted = self._admit_from_lane(self._source_lane)
        self._step_engine(Route.SOURCE)
        self._collect_captures()
        self._load_carried()
        # Rotate the lead target lane so native requests cannot starve transfers (which would hold
        # onto source captures). If the lead lane's front request doesn't fit yet, hold priority
        # until pending prefill drains so smaller requests from other lanes can't jump ahead.
        lanes = [self._native_lane, *self._transfer_lanes.values()]
        first = self._rounds % len(lanes)
        if self._reserved_target_lane in lanes:
            first = lanes.index(self._reserved_target_lane)
        self._reserved_target_lane = None
        order = lanes[first:] + lanes[:first]
        for index, lane in enumerate(order):
            added = self._admit_from_lane(lane)
            submitted += added
            if index == 0 and added == 0 and lane.ready:
                self._reserved_target_lane = lane
                break
        if self._reserved_target_lane is None:
            self._rounds += 1
        self._step_engine(Route.TARGET)
        for side in self._sides.values():
            self._reap_completed(side)
        # Fail loudly if both engines go idle while captures or queued requests remain.
        running = any(side.engine.has_work() for side in self._sides.values())
        if submitted or running or self._pending_captures:
            return list(self._step_updates.values())
        # Unblock and skip abandoned transfers first so cancelled holders release capture budget
        # before `_load_carried()` tries to admit waiting transfers.
        lanes = self._lanes
        for lane in lanes:
            lane.unblock_waiters()
            self._skip_abandoned(lane)
        self._load_carried()
        for lane in lanes:
            lane.unblock_waiters()
            self._skip_abandoned(lane)
        if not any(lane.pending for lane in lanes) and not self._pending_carried:
            if self._held_capture_tokens:
                raise RuntimeError("relay finished with captures left")
        elif not any(lane.ready for lane in lanes):
            raise RuntimeError("relay stalled with requests waiting")
        return list(self._step_updates.values())

    def _check_retraction_rate(self) -> None:
        self._window_rounds += 1
        if self._window_rounds < RETRACTION_WINDOW:
            return
        retracted = self.retractions - self._window_start
        finished = self._window_finished
        if retracted > RETRACTION_WARNING * finished:
            logger.warning(
                "Resin retracted %d running requests while %d requests finished in the last %d"
                " rounds. Each retracted request prefills its tokens again.",
                retracted,
                finished,
                self._window_rounds,
            )
        self._window_rounds = 0
        self._window_finished = 0
        self._window_start += retracted

    def _step_engine(self, route: Route) -> None:
        side = self._sides.get(route)
        if side is not None and side.engine.has_work():
            events = side.engine.step()
            for request_id, computed in side.runner.pop_prefill_progress().items():
                request = side.active.get(request_id)
                if request is not None and not request.prefilled and request.pending_tokens > 0:
                    done = min(computed, request.pending_tokens)
                    request.pending_tokens -= done
                    side.pending_prefill -= done
            for request_id in side.runner.pop_injected():
                request = side.active.get(request_id)
                if request is not None:
                    self._mark_injected(request)
            self._process_events(side, events)

    def _skip_abandoned(self, lane: "PrefixLane") -> None:
        while lane.ready and lane.ready[0].abandoned:
            skipped = lane.ready.popleft()
            if skipped.group is not None and skipped.ticket.route == Route.TRANSFER:
                self._release_group_member(skipped, mapped=False)

    # Drip ready requests into Resin up to INFLIGHT_STEPS chunks and CAPTURE_TOKENS, always
    # allowing one request when the side has no pending prefill so oversized prompts cannot stall.
    def _admit_from_lane(self, lane: "PrefixLane") -> int:
        lane.unblock_waiters()
        self._skip_abandoned(lane)
        if not lane.ready:
            return 0
        side = self._sides[lane.side]
        budget = INFLIGHT_STEPS * side.runner.prefill_chunk_size
        submitted = 0
        while lane.ready:
            request = lane.ready[0]
            if side.pending_prefill and side.pending_prefill + request.uncached_cost > budget:
                break
            held = self._held_capture_tokens
            if request.capture_length and held and held + request.capture_length > CAPTURE_TOKENS:
                break
            self._submit_to_engine(lane, lane.ready.popleft())
            submitted += 1
            self._skip_abandoned(lane)
        return submitted

    # Under Resin's decode overlap, cancelling one request can mark another's lease done one step
    # before its final token arrives, so keep generating requests active until that event lands or
    # the engine drains.
    def _reap_completed(self, side: "EngineSide") -> None:
        for request_id, request in list(side.active.items()):
            assert request.lease is not None
            if not request.lease.done:
                continue
            expects_event = (
                request.is_user_ticket
                and not request.stopped
                and request.ticket.sampling.max_output_tokens != 0
            )
            if expects_event and not request.finished and side.engine.has_work():
                continue
            del side.active[request_id]
            self._window_finished += 1
            self._mark_prefilled(side, request, mapped=not request.cancelled)
            request.ticket.done = True
            if request.cancelled:
                request.ticket.carried = None
            elif request.is_user_ticket:
                self._step_updates[id(request.ticket)] = request.ticket

    # Release a transfer group's source KV and mark tickets mapped as soon as injection finishes.
    def _mark_injected(self, request: "ScheduledRequest") -> None:
        self._release_group_member(request, mapped=True)

    def _release_group_member(self, request: "ScheduledRequest", *, mapped: bool) -> None:
        if request.injected:
            return
        request.injected = True
        if mapped and not request.ticket.done:
            request.ticket.mapped = True
        group = request.group
        if group is None or request.ticket.route != Route.TRANSFER:
            return
        group.remaining -= 1
        if group.remaining != 0:
            return
        self._held_capture_tokens -= group.held_tokens
        group.held_tokens = 0
        group.kv = None
        for ticket in group.tickets:
            ticket.carried = None

    # Once a request emits its first token (or finishes), its prefill/injection is complete.
    def _mark_prefilled(
        self, side: "EngineSide", request: "ScheduledRequest", *, mapped: bool = True
    ) -> None:
        if request.prefilled:
            return
        request.prefilled = True
        if request.pending_tokens:
            side.pending_prefill -= request.pending_tokens
            request.pending_tokens = 0
        self._release_group_member(request, mapped=mapped)

    def _submit_to_engine(self, lane: "PrefixLane", request: "ScheduledRequest") -> None:
        ticket = request.ticket
        salt = lane.salt
        if request.namespace is not None:
            salt = f"{lane.salt}/{request.namespace}"
        if ticket.cache_salt is not None:
            salt = f"{salt}/{ticket.cache_salt}"
        side = self._sides[lane.side]
        injection = request.injection
        injected_prefix = 0 if injection is None else injection.length
        lease = side.engine.submit(
            ticket.prompt,
            sampling_params=ticket.sampling,
            prompt_target_logprobs=ticket.targets,
            cache_salt=salt,
            cache_key=request.cache_key,
            score_targets_only=ticket.targets is not None,
            prompt_logprobs_start=ticket.prompt_logprobs_start,
            injected_prefix=injected_prefix,
        )
        request.lease = lease
        ticket.lease = lease
        self._queued.discard(id(ticket))
        # Drop wait-chain and injection references here so captures aren't pinned past submission;
        # the runner now owns the Injection until it finishes.
        request.waits_on = None
        request.injection = None
        request.pending_tokens = _prefill_cost(
            len(ticket.prompt), lease.cached_tokens, injected_prefix
        )
        side.active[lease.request_id] = request
        side.pending_prefill += request.pending_tokens
        if request.capture_length:
            request.capture = side.runner.capture(lease.request_id, request.capture_length)
            self._held_capture_tokens += request.capture_length
            self._pending_captures.append(request)
        if injection is not None:
            side.runner.inject(lease.request_id, injection)

    def _process_events(self, side: "EngineSide", events: Sequence[_Event]) -> None:
        for event in events:
            request = side.active.get(event.request_id)
            # Ignore events from steps that were already in flight when a request was cancelled.
            if request is None:
                continue
            self._mark_prefilled(side, request, mapped=not request.cancelled)
            if event.finished:
                request.finished = True
            if request.stopped or request.cancelled or not request.is_user_ticket:
                continue
            ticket = request.ticket
            self._step_updates[id(ticket)] = ticket
            ticket.tokens.append(event.token_id)
            assert ticket.lease is not None
            if event.finished:
                continue
            if ticket.stop is not None and ticket.stop(ticket.tokens):
                if not ticket.lease.done:
                    side.engine.cancel(ticket.lease)
                request.stopped = True

    def _collect_captures(self) -> None:
        capturing = self._pending_captures
        self._pending_captures = []
        for request in capturing:
            assert request.capture is not None
            kv = request.capture.kv
            if kv is None:
                assert request.lease is not None
                if request.lease.done:
                    if request.cancelled:
                        self._release_capture(request)
                        continue
                    raise RuntimeError("a source prefill finished without filling its capture")
                self._pending_captures.append(request)
                continue
            if request.cancelled:
                self._release_capture(request)
            elif request.group is None:
                request.ticket.exported = kv
                self._release_capture(request)
            else:
                request.group.tickets = [t for t in request.group.tickets if not t.done]
                if not request.group.tickets:
                    self._release_capture(request)
                else:
                    # The group holds the captured tokens until its last transfer is injected.
                    request.capture = None
                    request.group.held_tokens = request.capture_length
                    request.group.kv = kv
                    if self.on_source_cache is not None:
                        aligned = request.group.aligned
                        self.on_source_cache(aligned.source[: aligned.ncaptured_tokens], kv)
                    self._enqueue_transfers(request.group)

    # Load before entering transfer lanes so a half-drained group cannot block behind a new load.
    def _load_carried(self) -> None:
        target = self._sides.get(Route.TARGET)
        if target is None:
            return
        device = target.runner.device
        while self._pending_carried:
            group = self._pending_carried[0]
            group.tickets = [t for t in group.tickets if not t.done]
            if not group.tickets:
                self._pending_carried.popleft()
                continue
            carried = group.carried
            assert carried is not None
            # Zero-copy GPU pool views allocate no extra target VRAM; only count materialized loads.
            holds_memory = not (isinstance(carried, SequenceKV) and carried.keys.device == device)
            tokens = carried.tokens
            if (
                holds_memory
                and self._held_capture_tokens
                and self._held_capture_tokens + tokens > CAPTURE_TOKENS
            ):
                break
            self._pending_carried.popleft()
            kv = carried.load(device)
            if kv.tokens < group.aligned.ncaptured_tokens:
                raise ValueError("a carried source cache must cover the captured prompt")
            if kv.kv_shape != carried.kv_shape:
                raise ValueError(
                    f"carried cache loaded shape {kv.kv_shape}, expected {carried.kv_shape}"
                )
            group.kv = kv
            group.carried = None
            if kv is not carried:
                # Unpacked into a fresh GPU tensor, so tickets no longer need the carried view.
                for ticket in group.tickets:
                    ticket.carried = None
            if holds_memory:
                group.held_tokens = kv.tokens
                self._held_capture_tokens += kv.tokens
            self._enqueue_transfers(group)

    def _enqueue_transfers(self, group: "TransferGroup") -> None:
        aligned = group.aligned
        kv = group.kv
        assert kv is not None
        group.remaining = len(group.tickets)
        first = group.tickets[0]
        # Leading zeros are unread placeholders for the native target head positions.
        alignment = np.asarray([0] * aligned.head + list(aligned.indices), dtype=np.int64)
        head = None
        if aligned.head:
            head = self._target_head_kv(tuple(first.prompt[: aligned.head]))
        namespace = _alignment_namespace(first.prefix, aligned)
        for ticket in group.tickets:
            assert ticket.mapper is not None
            mapper = self._mappers[ticket.mapper]
            request = ScheduledRequest(ticket, group, _cache_key(ticket), namespace)
            request.injection = Injection(kv, mapper, ticket.prefix_length, alignment, head)
            lane = self._transfer_lanes.get(ticket.mapper)
            if lane is None:
                lane = PrefixLane(Route.TARGET, f"transfer/{ticket.mapper}")
                self._transfer_lanes[ticket.mapper] = lane
            lane.push(request)

    def _target_head_kv(self, tokens: tuple[int, ...]) -> SequenceKV:
        head = self._head_kv_cache.get(tokens)
        if head is not None:
            self._head_kv_cache.move_to_end(tokens)
            return head
        head = self._sides[Route.TARGET].runner.own_kv(list(tokens))
        self._head_kv_cache[tokens] = head
        if len(self._head_kv_cache) > HEAD_CACHE_LIMIT:
            self._head_kv_cache.popitem(last=False)
        return head


@dataclass(eq=False)
class EngineSide:
    runner: RelayRunner
    engine: _Engine
    active: dict[int, "ScheduledRequest"] = field(default_factory=dict[int, "ScheduledRequest"])
    pending_prefill: int = 0


@dataclass(eq=False)
class TransferGroup:
    aligned: TokenAlignment
    tickets: list[Ticket] = field(default_factory=list[Ticket])
    carried: CarriedKV | None = None
    kv: SequenceKV | None = None
    # Captured or loaded tokens counted against CAPTURE_TOKENS until the last transfer injects.
    held_tokens: int = 0
    remaining: int = 0


# Identity-hashed (`eq=False`) so PrefixLane.waiting can key directly by request object.
@dataclass(eq=False)
class ScheduledRequest:
    ticket: Ticket
    group: "TransferGroup | None" = None
    cache_key: list[int] | None = None
    namespace: str | None = None
    injection: Injection | None = None
    capture: Capture | None = None
    waits_on: "ScheduledRequest | None" = None
    shared_prefix: int = 0
    expected_cached: int = 0
    pending_tokens: int = 0
    lease: RequestLease | None = None
    injected: bool = False
    prefilled: bool = False
    finished: bool = False
    # Set once stop() cancels the request so in-flight overlap tokens are ignored.
    stopped: bool = False
    # Set once Relay.cancel() cancels the request; suppresses step updates and mapped signals.
    cancelled: bool = False

    @cached_property
    def tokens(self) -> npt.NDArray[np.int64]:
        identity = self.ticket.prompt if self.cache_key is None else self.cache_key
        return np.asarray(identity, dtype=np.int64)

    @property
    def capture_length(self) -> int:
        length = self.ticket.export_length
        return 0 if length is None else length

    @property
    def is_user_ticket(self) -> bool:
        # Internal source exports created for a transfer group are not surfaced to callers.
        return self.group is None or self.ticket.route != Route.SOURCE

    @property
    def abandoned(self) -> bool:
        if self.ticket.done:
            return True
        return (
            self.group is not None
            and self.ticket.route == Route.SOURCE
            and all(t.done for t in self.group.tickets)
        )

    # Matches Resin's Engine::submit / PrefixCache::find prefix-restoration rule.
    @property
    def reusable_prefix(self) -> int:
        ticket = self.ticket
        if ticket.targets is None:
            if ticket.sampling.prompt_logprobs or ticket.sampling.prompt_top_logprobs > 0:
                if ticket.prompt_logprobs_start > 0:
                    return ticket.prompt_logprobs_start - 1
                return 0
            return len(ticket.prompt) - 1
        for position, row in enumerate(ticket.targets):
            if row:
                return position - 1
        return 0

    @property
    def cached_prefix_end(self) -> int:
        return (len(self.ticket.prompt) - 1) // PAGE_TOKENS * PAGE_TOKENS

    @property
    def uncached_cost(self) -> int:
        injected = 0 if self.injection is None else self.injection.length
        return _prefill_cost(len(self.ticket.prompt), self.expected_cached, injected)


def _prefill_cost(prompt_length: int, cached: int, injected_prefix: int) -> int:
    injected = max(0, min(injected_prefix, prompt_length) - cached)
    computed = max(0, prompt_length - max(cached, injected_prefix))
    return computed + injected // INJECTED_BATCH_MULTIPLIER


# Staggers requests that share a prompt prefix until the earlier request has populated Resin's
# prefix cache (at a finished prompt end or an earlier branch point), avoiding redundant parallel
# prefills on few-shot groups.
@dataclass(eq=False)
class PrefixLane:
    side: Route
    salt: str
    ready: deque[ScheduledRequest] = field(default_factory=deque[ScheduledRequest])
    waiting: dict[ScheduledRequest, list[ScheduledRequest]] = field(
        default_factory=dict[ScheduledRequest, list[ScheduledRequest]]
    )
    # Weak references per (namespace, cache_salt) so finished tickets and caches can be freed.
    recent_by_namespace: OrderedDict[
        tuple[str | None, str | None],
        tuple[npt.NDArray[np.int64], weakref.ref[ScheduledRequest]],
    ] = field(
        default_factory=OrderedDict[
            tuple[str | None, str | None],
            tuple[npt.NDArray[np.int64], weakref.ref[ScheduledRequest]],
        ]
    )

    def push(self, request: ScheduledRequest) -> None:
        owner = None
        history_key = (request.namespace, request.ticket.cache_salt)
        previous = self.recent_by_namespace.get(history_key)
        if previous is not None:
            last_tokens, last_ref = previous
            common = _common_prefix(last_tokens, request.tokens)
            shared = min(common, request.reusable_prefix)
            request.shared_prefix = shared // PAGE_TOKENS * PAGE_TOKENS
            last = last_ref()
            if (
                request.shared_prefix
                and last is not None
                and not (last.abandoned and last.lease is None)
            ):
                # Walk back to find an owner ending at `shared_prefix`, else the earliest sibling
                # branching at `shared_prefix`, else the owner computing those shared pages.
                owner = last
                brancher = None
                while owner is not None and owner.shared_prefix >= request.shared_prefix:
                    if owner.shared_prefix == request.shared_prefix:
                        brancher = owner
                    owner = owner.waits_on
                ends_at_branch = (
                    owner is not None and owner.cached_prefix_end == request.shared_prefix
                )
                if not ends_at_branch and brancher is not None:
                    owner = brancher
                if ends_at_branch or brancher is not None:
                    request.expected_cached = request.shared_prefix
        self.recent_by_namespace[history_key] = (request.tokens, weakref.ref(request))
        self.recent_by_namespace.move_to_end(history_key)
        if len(self.recent_by_namespace) > NAMESPACE_HISTORY_LIMIT:
            self.recent_by_namespace.popitem(last=False)
        if owner is None:
            self.ready.append(request)
            return
        request.waits_on = owner
        if owner in self.waiting:
            self.waiting[owner].append(request)
        else:
            self.waiting[owner] = [request]

    # Prepend unblocked waiters to `ready` so they run while shared pages are still hot in Resin.
    def unblock_waiters(self) -> None:
        freed: list[ScheduledRequest] = []
        for owner, waiters in list(self.waiting.items()):
            if owner.abandoned or owner.prefilled:
                freed.extend(waiters)
                del self.waiting[owner]
                continue
            lease = owner.lease
            if lease is None:
                continue
            left: list[ScheduledRequest] = []
            for request in waiters:
                if lease.cached_tokens >= request.shared_prefix:
                    freed.append(request)
                else:
                    left.append(request)
            if left:
                self.waiting[owner] = left
            else:
                del self.waiting[owner]
        self.ready.extendleft(reversed(freed))

    def clear_history(self) -> None:
        self.recent_by_namespace.clear()

    @property
    def pending(self) -> bool:
        return bool(self.ready or self.waiting)


def _export_ticket(prompt: list[int], length: int, cache_salt: str | None = None) -> Ticket:
    return Ticket(prompt, Route.SOURCE, PREFILL, export_length=length, cache_salt=cache_salt)


def _resolve_alignment(ticket: Ticket) -> TokenAlignment:
    if ticket.aligned is not None:
        return ticket.aligned
    return TokenAlignment.identity(ticket.prompt, ticket.prefix_length)


# Tag computed suffix tokens so transfers of different lengths share mapped pages up to their
# common prefix without falsely matching a mapped page against a natively computed one.
def _cache_key(ticket: Ticket) -> list[int]:
    length = ticket.prefix_length
    computed = [token | COMPUTED for token in ticket.prompt[length:]]
    return ticket.prompt[:length] + computed


# Identity alignments share the default namespace, while cross-tokenizer ones are isolated by a
# digest of their source prompt, head length, and alignment indices.
def _alignment_namespace(prefix: tuple[int, ...], aligned: TokenAlignment) -> str | None:
    if (
        aligned.head == 0
        and aligned.ncaptured_tokens == len(prefix)
        and aligned.indices == tuple(range(len(prefix)))
        and aligned.captured_digest() == TokenAlignment.tokens_digest(prefix)
    ):
        return None
    tail = np.asarray([aligned.head, -1, *aligned.indices], dtype=np.int64).tobytes()
    digest = hashlib.blake2b(aligned.captured_digest().encode() + b":" + tail, digest_size=16)
    return f"aligned/{digest.hexdigest()}"


def _check_cache_shape(actual: tuple[int, int, int], expected: ModelShape, label: str) -> None:
    if actual != expected.kv_shape:
        raise ValueError(
            f"{label} has (layers, KV heads, head dim) {actual}, and the mapper needs"
            f" {expected.kv_shape}"
        )


def _has_out_of_range_tokens(ids: Sequence[int], vocab: int) -> bool:
    return min(ids) < 0 or max(ids) >= vocab


def _common_prefix(a: npt.NDArray[np.int64], b: npt.NDArray[np.int64]) -> int:
    n = min(len(a), len(b))
    differ = np.flatnonzero(a[:n] != b[:n])
    if len(differ) == 0:
        return n
    return int(differ[0])
