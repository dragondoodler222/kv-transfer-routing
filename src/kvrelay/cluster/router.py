# Single-threaded cluster router: selects workers by pool load, coordinates two-stage prefill ->
# decode KV transfer handoffs, and records per-request stage timelines (`time.perf_counter()`).

import graphlib
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import msgspec

from kvrelay.alignment import TokenAlignment
from kvrelay.cluster.messages import (
    ClusterPeers,
    ExportReady,
    Generate,
    Mailbox,
    Message,
    MetricsRequest,
    Prefill,
    RequestRejected,
    Sampling,
    Shutdown,
    Tokens,
    TransferStage,
    TransferStats,
    WorkerFailed,
    WorkerHello,
    WorkerMetrics,
    check_token_ids,
)
from kvrelay.routes import Route


# A handler takes over a route's requests. It sends its own messages under ids it claims on the
# router, and the router passes it every message for those ids.
@runtime_checkable  # beartype checks Protocol hints only on runtime-checkable protocols
class RouteHandler(Protocol):
    # Refuses requests the handler can't serve. Router.check calls it on HTTP threads before any
    # route of a request is submitted, so it reads only the request and the handler's settings.
    def check(self, request: "RouterRequest") -> None: ...

    # Returns the id of the request it registered.
    def start(self, router: "Router", request: "RouterRequest", now: float) -> int: ...

    # Returns a request id when that request finishes.
    def handle(
        self,
        router: "Router",
        message: ExportReady | TransferStage | Tokens | RequestRejected,
        now: float,
    ) -> int | None: ...


# `maps` is False for split (same-model disaggregated) routes using the identity mapper.
@dataclass(frozen=True, slots=True)
class RoutePlan:
    decode: str
    relay_route: Route = Route.TARGET
    mapper: str | None = None
    prefill: str | None = None
    maps: bool = False
    handler: RouteHandler | None = None

    # Bookings are keyed by (id, worker), so a transfer cannot prefill and decode on the same pool.
    def __post_init__(self) -> None:
        if self.prefill == self.decode:
            raise ValueError("a transfer within its decode pool leaves the prefill pool out")
        if self.prefill is not None and self.relay_route != Route.TRANSFER:
            raise ValueError("only a transfer prefills on another pool")
        if self.maps and self.relay_route != Route.TRANSFER:
            raise ValueError("only a transfer maps a cache")
        if (self.mapper is not None) != (self.relay_route == Route.TRANSFER):
            raise ValueError("a transfer plan needs a mapper, and non-transfer plans take none")


@dataclass(frozen=True, slots=True)
class RouterRequest:
    route: str
    prompt: list[int]
    sampling: Sampling
    aligned: TokenAlignment | None = None
    cache_salt: str | None = None


@dataclass(slots=True)
class Timeline:
    route: str
    prompt_tokens: int
    sent: float
    workers: tuple[str, ...]
    stages: dict[str, float] = field(default_factory=dict[str, float])
    transfer: TransferStats | None = None
    token_times: list[float] = field(default_factory=list[float])
    tokens: list[int] = field(default_factory=list[int])
    done: float | None = None
    error: str | None = None
    # Populated on transfers so verify/serving.py can check transfer bytes against carried_tokens.
    source_tokens: int | None = None
    carried_tokens: int | None = None
    # Numbers a route handler reports per request. Bench-serve averages each one.
    extra: dict[str, float] = field(default_factory=dict[str, float])


# Workers rebuild the trivial alignment themselves, so it isn't sent.
def wire_aligned(generate: Generate) -> TokenAlignment | None:
    aligned = generate.aligned
    if aligned is None:
        return None
    if (
        aligned.head == 0
        and aligned.ncaptured_tokens == aligned.length == len(generate.prompt) - 1
        and aligned.source[: aligned.ncaptured_tokens] == tuple(generate.prompt[: aligned.length])
        and aligned.indices == tuple(range(aligned.length))
    ):
        return None
    return aligned.stripped_source()


# Reject remote transfer pool cycles (A -> B -> ... -> A) that could deadlock pool memory.
def check_acyclic(edges: list[tuple[str, str]]) -> None:
    sorter: graphlib.TopologicalSorter[str] = graphlib.TopologicalSorter()
    for source, destination in sorted(edges):
        sorter.add(source, destination)
    try:
        sorter.prepare()
    except graphlib.CycleError as error:
        cycle = " -> ".join(reversed(error.args[1]))
        raise ValueError(f"routes form a cycle of pools {cycle}") from None


class Router:
    def __init__(self, bind: str, plans: Mapping[str, RoutePlan]) -> None:
        remote = [
            (plan.prefill, plan.decode) for plan in plans.values() if plan.prefill is not None
        ]
        check_acyclic(remote)
        self._mailbox = Mailbox(bind)
        self.plans = dict(plans)
        decoding = {plan.decode for plan in self.plans.values()}
        self._prefill_only = {
            plan.prefill
            for plan in self.plans.values()
            if plan.prefill is not None and plan.prefill not in decoding
        }
        self.peers: dict[str, WorkerHello] = {}
        self.pools: dict[str, list[str]] = {}
        self.load: dict[str, int] = {}
        self.tokens: dict[str, int] = {}
        self._booked_tokens: dict[tuple[int, str], int] = {}
        self._in_flight: set[int] = set()
        self._exporting: dict[int, Generate] = {}
        self._owners: dict[int, RouteHandler] = {}
        # Round-robin tie-breaker per pool (a shared counter advances twice per transfer and skews
        # even-sized pools).
        self._rr_cursor: dict[str, int] = {}
        self._finished: list[int] = []
        self.timelines: dict[int, Timeline] = {}
        self.stats: dict[str, WorkerMetrics] = {}
        self._next = 0
        # Polls worker liveness at most once per second to catch SIGKILL/OOM without waitpid churn.
        self._check: Callable[[], None] = lambda: None
        self._next_check = 0.0

    def start(
        self, workers: int, timeout: float = 1800.0, check: Callable[[], None] = lambda: None
    ) -> None:
        self._check = check
        deadline = time.monotonic() + timeout
        while len(self.peers) < workers:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"{len(self.peers)} of {workers} workers said hello")
            for message in self._mailbox.receive(min(1.0, left)):
                if isinstance(message, WorkerHello):
                    if message.worker in self.peers:
                        raise ValueError(f"two workers said hello as {message.worker}")
                    self.peers[message.worker] = message
                    self.pools.setdefault(message.pool, []).append(message.worker)
                    self.load[message.worker] = 0
                    self.tokens[message.worker] = 0
                else:
                    self._handle(message)
            check()
        for pool in self.pools.values():
            pool.sort()
        used = {plan.decode for plan in self.plans.values()} | {
            plan.prefill for plan in self.plans.values() if plan.prefill is not None
        }
        missing = used - set(self.pools)
        if missing:
            raise ValueError(f"no workers in pools {sorted(missing)}")
        peers = ClusterPeers(list(self.peers.values()))
        for worker in self.peers:
            self.send(worker, peers)

    # Safe to call from HTTP threads because it reads only immutable `plans`.
    def check(self, request: RouterRequest) -> None:
        plan = self.plans.get(request.route)
        if plan is None:
            raise ValueError(f"no route {request.route}")
        request.sampling.check()
        if request.sampling.max_tokens == 0:
            raise ValueError("a request must generate at least one token")
        if not request.prompt:
            raise ValueError("the prompt is empty")
        check_token_ids(request.prompt, "prompt token ids")
        if plan.relay_route == Route.TRANSFER and len(request.prompt) < 2:
            raise ValueError("a transfer maps at least one token and computes one")
        aligned = request.aligned
        if aligned is not None:
            if plan.relay_route != Route.TRANSFER:
                raise ValueError("only a transfer has an alignment")
            aligned.check(len(request.prompt))
            if len(aligned.source) < aligned.ncaptured_tokens:
                raise ValueError("a transfer request needs the source prompt tokens")
            check_token_ids(aligned.source[: aligned.ncaptured_tokens], "source token ids")
        if plan.handler is not None:
            plan.handler.check(request)

    def alloc_id(self, owner: RouteHandler | None = None) -> int:
        req_id = self._next
        self._next += 1
        if owner is not None:
            self._owners[req_id] = owner
        return req_id

    def pool_size(self, pool: str) -> int:
        return len(self.pools[pool])

    def register_request(self, req_id: int, timeline: Timeline) -> None:
        self.timelines[req_id] = timeline
        self._in_flight.add(req_id)

    def complete_request(self, req_id: int) -> None:
        self._in_flight.discard(req_id)

    def claim(self, req_id: int, handler: RouteHandler) -> None:
        self._owners[req_id] = handler

    def disown(self, req_id: int) -> None:
        del self._owners[req_id]

    # Dispatches a request either to its remote prefill pool (for a two-stage transfer) or straight
    # to its decode pool, returning (prefill_worker, decode_worker).
    def start_transfer(
        self, generate: Generate, plan: RoutePlan, *, exclude: str | None = None
    ) -> tuple[str | None, str | None]:
        if plan.prefill is not None:
            source = generate.prompt if generate.aligned is None else generate.aligned.source
            carried = generate.carried_tokens
            prefill = self.pick(plan.prefill)
            self.send(
                prefill,
                Prefill(
                    generate.id, list(source[:carried]), carried, cache_salt=generate.cache_salt
                ),
            )
            self.book(prefill, generate.id, carried)
            return prefill, None
        decode = self.pick(plan.decode, exclude=exclude)
        self.send(decode, generate)
        self.book(decode, generate.id, len(generate.prompt))
        return None, decode

    # Picks the decode worker only after export completes so prefill time doesn't skew decode load.
    def forward_export(
        self,
        timeline: Timeline,
        generate: Generate,
        exported: ExportReady,
        now: float,
        *,
        exclude: str | None = None,
    ) -> str:
        timeline.stages["exported"] = now
        decode = self.pick(self.plans[timeline.route].decode, exclude=exclude)
        self.book(decode, generate.id, len(generate.prompt))
        timeline.workers = (*timeline.workers, decode)
        self.send(
            decode,
            msgspec.structs.replace(generate, aligned=wire_aligned(generate), cache=exported),
        )
        return decode

    def generate(self, request: RouterRequest, *, checked: bool = False) -> int:
        now = time.perf_counter()
        if not checked:
            self.check(request)
        plan = self.plans[request.route]
        if plan.handler is not None:
            return plan.handler.start(self, request, now)
        req_id = self.alloc_id()
        generate = Generate(
            req_id,
            request.prompt,
            request.sampling,
            plan.relay_route,
            plan.mapper,
            request.aligned,
            cache_salt=request.cache_salt,
        )
        prefill, decode = self.start_transfer(generate, plan)
        if prefill is not None:
            self._exporting[req_id] = generate
            workers: tuple[str, ...] = (prefill,)
        else:
            assert decode is not None
            workers = (decode,)
        timeline = Timeline(request.route, len(request.prompt), now, workers)
        if plan.relay_route == Route.TRANSFER:
            source = request.prompt if request.aligned is None else request.aligned.source
            timeline.source_tokens = len(source)
            timeline.carried_tokens = generate.carried_tokens
        self.register_request(req_id, timeline)
        return req_id

    def _receive(self, timeout: float) -> list[int]:
        now = time.monotonic()
        if now >= self._next_check:
            self._check()
            self._next_check = now + 1.0
        finished: list[int] = []
        for message in self._mailbox.receive(timeout):
            req_id = self._handle(message)
            if req_id is not None:
                finished.append(req_id)
        return finished

    def wake(self) -> None:
        self._mailbox.wake()

    def poll(self, timeout: float = 0.0) -> list[int]:
        finished, self._finished = self._finished, []
        finished.extend(self._receive(0.0 if finished else timeout))
        return finished

    @property
    def in_flight(self) -> int:
        return len(self._in_flight)

    def report(self, timeout: float = 60.0) -> dict[str, WorkerMetrics]:
        self.stats.clear()
        for worker in self.peers:
            self.send(worker, MetricsRequest())
        deadline = time.monotonic() + timeout
        while len(self.stats) < len(self.peers):
            left = deadline - time.monotonic()
            if left <= 0:
                break
            self._finished.extend(self._receive(min(1.0, left)))
        return dict(self.stats)

    def shutdown(self) -> None:
        for worker in self.peers:
            self.send(worker, Shutdown())
        self._mailbox.close(linger=1.0)

    # Drop unsent messages immediately (used after killing workers so close doesn't linger).
    def close(self) -> None:
        self._mailbox.close()

    def pick(self, pool: str, *, exclude: str | None = None) -> str:
        workers = self.pools[pool]
        turn = self._rr_cursor.get(pool, 0) + 1
        # A pick that excludes a worker pairs with the pick that chose it, which took the turn.
        # Taking another would land every first pick on the same parity in even-sized pools.
        if exclude is None:
            self._rr_cursor[pool] = turn

        # Balance prefill-only pools by prompt tokens first, and decode pools by request count.
        tokens_first = pool in self._prefill_only
        candidates: range | list[int] = (
            range(len(workers))
            if exclude is None or len(workers) <= 1
            else [index for index, worker in enumerate(workers) if worker != exclude]
        )

        def busy(index: int) -> tuple[int, int, int]:
            worker = workers[index]
            rotation = (index - turn) % len(workers)
            if tokens_first:
                return self.tokens[worker], self.load[worker], rotation
            return self.load[worker], self.tokens[worker], rotation

        return workers[min(candidates, key=busy)]

    def book(self, worker: str, req_id: int, tokens: int) -> None:
        self.load[worker] += 1
        self.tokens[worker] += tokens
        self._booked_tokens[req_id, worker] = tokens

    def release(self, worker: str, req_id: int) -> None:
        tokens = self._booked_tokens.pop((req_id, worker), None)
        if tokens is None:
            return
        self.load[worker] -= 1
        self.tokens[worker] -= tokens

    def send(self, worker: str, message: Message) -> None:
        self._mailbox.send(self.peers[worker].address, message)

    def _finish(self, req_id: int, timeline: Timeline, now: float) -> int:
        timeline.done = now
        self.complete_request(req_id)
        for worker in timeline.workers:
            self.release(worker, req_id)
        return req_id

    def _handle(self, message: Message) -> int | None:
        now = time.perf_counter()
        if isinstance(message, (ExportReady, TransferStage, Tokens, RequestRejected)):
            owner = self._owners.get(message.id)
            if owner is not None:
                return owner.handle(self, message, now)
        if isinstance(message, ExportReady):
            # Keep the prefill worker booked until `TransferStage("fetched")` arrives.
            timeline = self.timelines[message.id]
            self.forward_export(timeline, self._exporting.pop(message.id), message, now)
        elif isinstance(message, TransferStage):
            timeline = self.timelines[message.id]
            timeline.stages[message.stage] = now
            if message.transfer is not None:
                timeline.transfer = message.transfer
            if message.stage == "fetched" and len(timeline.workers) > 1:
                self.release(timeline.workers[0], message.id)
        elif isinstance(message, Tokens):
            timeline = self.timelines[message.id]
            timeline.tokens += message.tokens
            timeline.token_times += [now] * len(message.tokens)
            if message.done:
                return self._finish(message.id, timeline, now)
        elif isinstance(message, RequestRejected):
            timeline = self.timelines[message.id]
            timeline.error = message.error
            self._exporting.pop(message.id, None)
            return self._finish(message.id, timeline, now)
        elif isinstance(message, WorkerMetrics):
            self.stats[message.worker] = message
        elif isinstance(message, WorkerFailed):
            raise RuntimeError(f"worker {message.worker} failed:\n{message.error}")
        else:
            raise RuntimeError(f"the router can't handle {type(message).__name__}")
        return None
