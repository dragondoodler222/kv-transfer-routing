# Worker event loop shared by dense, external, and replay backends.
# `serve()` runs ZMQ and NIXL on a background I/O thread so fetches overlap blocking GPU steps.
# Prefills and fetches wait until pool room is free, and per-request ValueErrors return
# RequestRejected.

import queue
import sys
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

import msgspec
import torch
from torch import Tensor

from kvrelay.cluster.messages import (
    Cancel,
    ClusterPeers,
    ExportReady,
    Generate,
    Mailbox,
    Message,
    MetricsRequest,
    Prefill,
    RequestRejected,
    Shutdown,
    Tokens,
    TransferStage,
    WorkerFailed,
    WorkerMetrics,
)
from kvrelay.cluster.settings import WorkerConfig
from kvrelay.cluster.transport import WorkerTransport

IDLE_SECONDS = 0.001
# Short poll wait when waiting on pool room: NIXL notifications and CUDA events don't wake ZMQ.
ROOM_SECONDS = 0.001
# Pause when NIXL transfers or GPU staging copies are in flight so polling doesn't spin a core.
ACTIVE_IO_SECONDS = 0.0001
# Look past a blocked queue head when admitting smaller requests onto a fragmented pool.
_POOL_SCAN = 8
# Urgency levels reduced via MAX across lockstep replicas.
WAIT_IDLE = 0
WAIT_ROOM = 1
WAIT_BUSY = 2
WAIT_SECONDS = (IDLE_SECONDS, ROOM_SECONDS, 0.0)


@dataclass
class Events:
    tokens: list[Tokens] = field(default_factory=list[Tokens])
    exports: list[tuple[int, dict[str, Tensor]]] = field(
        default_factory=list[tuple[int, dict[str, Tensor]]]
    )
    mapped: list[int] = field(default_factory=list[int])
    released: list[int] = field(default_factory=list[int])
    released_exports: list[int] = field(default_factory=list[int])
    rejected: list[tuple[int, str]] = field(default_factory=list[tuple[int, str]])

    @property
    def any(self) -> bool:
        return bool(
            self.tokens
            or self.exports
            or self.mapped
            or self.released
            or self.released_exports
            or self.rejected
        )


@runtime_checkable
class WorkerBackend(Protocol):
    @property
    def busy(self) -> bool: ...

    @property
    def wait_level(self) -> int: ...

    def generate(self, request: Generate, cache: dict[str, Tensor] | None) -> None: ...

    def export_bytes(self, length: int) -> int: ...

    def prefill(self, request: Prefill) -> None: ...

    def cancel(self, id: int) -> bool: ...

    def step(self) -> Events: ...

    def stop(self, told: bool, wait_level: int) -> bool: ...

    def metrics(self) -> dict[str, Any]: ...


class SingleRankBackend:
    @property
    def busy(self) -> bool:
        raise NotImplementedError

    @property
    def wait_level(self) -> int:
        return WAIT_BUSY if self.busy else WAIT_IDLE

    def cancel(self, id: int) -> bool:
        return False

    def stop(self, told: bool, wait_level: int) -> bool:
        return told


# Work the IO thread hands the backend thread, besides the wire messages it forwards as they are.
@dataclass(frozen=True)
class StartRequest:
    request: Generate
    cache: dict[str, Tensor] | None


type _BackendWork = StartRequest | Prefill | Cancel | MetricsRequest | Shutdown


# What the backend thread hands back. `ready` marks when the GPU is done with the step's buffers.
@dataclass(frozen=True)
class StepEvents:
    events: Events
    ready: "torch.cuda.Event | None"


type _BackendResult = StepEvents | WorkerMetrics | None


@dataclass
class WorkerServer:
    transport: WorkerTransport
    backend: WorkerBackend
    _prefills: deque[Prefill] = field(default_factory=deque[Prefill])
    _reads: deque[Generate] = field(default_factory=deque[Generate])
    _reading: dict[int, Generate] = field(default_factory=dict[int, Generate])
    _cancelled_fetches: set[int] = field(default_factory=set[int])
    _cancelled_exports: set[int] = field(default_factory=set[int])
    _to_backend: queue.SimpleQueue[_BackendWork] = field(
        default_factory=queue.SimpleQueue[_BackendWork]
    )
    _from_backend: queue.SimpleQueue[_BackendResult] = field(
        default_factory=queue.SimpleQueue[_BackendResult]
    )
    _wake: threading.Event = field(default_factory=threading.Event)
    # The IO side stops staging exports and admitting work once told to shut down.
    _io_stopping: bool = False
    _stopping: bool = False
    _backend_stopped: bool = False
    # The IO side's urgency, published for the backend's lockstep stop vote. A plain int store is
    # atomic, and a vote one pass stale only delays a peer by one wait.
    _io_wait_level: int = WAIT_IDLE

    @property
    def name(self) -> str:
        return self.transport.name

    # The IO thread runs `_io_pass` and this thread runs `_backend_pass`, so NIXL and ZeroMQ work
    # overlaps blocking GPU steps.
    def serve(self) -> None:
        self.transport.tell_router(self.transport.hello())
        connected, initial = self._wait_for_peers()
        if not connected:
            return
        io_error: list[BaseException] = []
        cuda_device: int | None = None
        if self.transport.device.type == "cuda":
            device_index = cast(int | None, self.transport.device.index)
            cuda_device = torch.cuda.current_device() if device_index is None else device_index

        def io_loop() -> None:
            try:
                if cuda_device is not None:
                    torch.cuda.set_device(cuda_device)
                messages = initial
                while not (self._backend_stopped and self._from_backend.empty()):
                    progressed = self._io_pass(messages)
                    messages = []
                    if self._backend_stopped:
                        continue
                    busy = progressed or self.transport.busy
                    timeout = 0.0 if busy else WAIT_SECONDS[self._local_wait_level()]
                    messages = self.transport.receive(timeout)
                    if not messages and not progressed and self.transport.busy:
                        time.sleep(ACTIVE_IO_SECONDS)
            except BaseException as error:
                io_error.append(error)
                self._wake.set()

        thread = threading.Thread(target=io_loop, name=f"{self.name}-io", daemon=True)
        thread.start()
        try:
            while True:
                if io_error:
                    raise io_error[0]
                if not self._backend_pass():
                    break
                wait = WAIT_SECONDS[self.backend.wait_level]
                if wait > 0 and self._to_backend.empty() and not io_error:
                    self._wake.clear()
                    if self._to_backend.empty() and not io_error:
                        self._wake.wait(wait)
        finally:
            self._from_backend.put(None)
            self.transport.wake()
            thread.join(timeout=10.0)

    # Tests drive the worker in order on one thread, through the same passes and queues as serve().
    def step_once(self, messages: list[Message]) -> bool:
        self._io_pass(messages)
        if not self._backend_pass():
            return False
        self._io_pass([])
        return True

    # Returns whether anything moved.
    def _io_pass(self, messages: list[Message]) -> bool:
        progressed = self._drain_backend()
        # A stopped backend takes no new work, and its transport is about to close.
        if self._backend_stopped:
            return progressed
        for message in messages:
            self._accept(message)
            progressed = True
        if not self._io_stopping and self._pump_transfers():
            progressed = True
        # Only vote WAIT_ROOM when transfers are blocked on pool space, never WAIT_BUSY for
        # background IO (which would spin gloo all-reduces across lockstep replicas).
        self._io_wait_level = WAIT_ROOM if (self._prefills or self._reads) else WAIT_IDLE
        return progressed

    # Returns False once the backend agrees to stop.
    def _backend_pass(self) -> bool:
        work: list[_BackendWork] = []
        while True:
            try:
                work.append(self._to_backend.get_nowait())
            except queue.Empty:
                break
        told = any(isinstance(item, Shutdown) for item in work)
        if told:
            self._stopping = True
        incoming = not self._stopping and any(
            isinstance(item, (StartRequest, Prefill)) for item in work
        )
        level = max(WAIT_BUSY if incoming else WAIT_IDLE, self._io_wait_level)
        if self.backend.stop(told, level):
            return False
        if not self._stopping:
            for item in work:
                self._apply(item)
        events = self.backend.step()
        if events.any:
            self._reply(StepEvents(events, self.transport.current_event()))
        return True

    def _apply(self, item: _BackendWork) -> None:
        if isinstance(item, StartRequest):
            try:
                self.backend.generate(item.request, item.cache)
            except ValueError as error:
                self._reply(
                    StepEvents(
                        Events(rejected=[(item.request.id, str(error))]),
                        self.transport.current_event(),
                    )
                )
        elif isinstance(item, Prefill):
            try:
                self.backend.prefill(item)
            except ValueError as error:
                self._reply(StepEvents(Events(rejected=[(item.id, str(error))]), None))
        elif isinstance(item, Cancel):
            if not self.backend.cancel(item.id):
                self._reply(
                    StepEvents(
                        Events(released_exports=[item.id]),
                        self.transport.current_event(),
                    )
                )
        elif isinstance(item, MetricsRequest):
            self._reply(WorkerMetrics(self.name, self.backend.metrics()))

    def _hand_off(self, item: _BackendWork) -> None:
        self._to_backend.put(item)
        self._wake.set()

    def _reply(self, result: _BackendResult) -> None:
        self._from_backend.put(result)
        self.transport.wake()

    def _drain_backend(self) -> bool:
        progressed = False
        while True:
            try:
                result = self._from_backend.get_nowait()
            except queue.Empty:
                return progressed
            progressed = True
            match result:
                case StepEvents():
                    stage = not self._io_stopping
                    self._dispatch_events(result.events, ready=result.ready, stage_exports=stage)
                case WorkerMetrics():
                    self.transport.tell_router(result)
                case None:
                    self._backend_stopped = True

    def _accept(self, message: Message) -> None:
        if isinstance(message, Shutdown):
            self._io_stopping = True
            self._hand_off(message)
        elif isinstance(message, Generate):
            if message.cache is None:
                self._hand_off(StartRequest(message, None))
            else:
                self._reads.append(message)
        elif isinstance(message, Prefill):
            self._prefills.append(message)
        elif isinstance(message, Cancel):
            if not self._cancel_queued(message.id):
                if self.transport.has_export(message.id):
                    self._cancelled_exports.add(message.id)
                self._hand_off(message)
        elif isinstance(message, MetricsRequest):
            self._hand_off(message)
        else:
            raise RuntimeError(f"{self.name} can't handle {type(message).__name__}")

    def _pump_transfers(self) -> bool:
        used_before = self.transport.used_bytes
        progressed = bool(self.transport.reclaim_pool()) or self.transport.used_bytes < used_before
        for id, tensors in self.transport.poll_staged_exports():
            progressed = True
            if id in self._cancelled_exports:
                self._cancelled_exports.discard(id)
                self.transport.release_export(id)
            else:
                self.transport.tell_router(ExportReady(id, self.name, tensors))
        if _admit(self._prefills, self._admit_prefill):
            progressed = True
        if _admit(self._reads, self._start_fetch):
            progressed = True
        for id, tensors, transfer in self.transport.poll_fetches():
            progressed = True
            self.transport.tell_router(TransferStage(id, "fetched", transfer))
            request = self._reading.pop(id)
            if id in self._cancelled_fetches:
                self._cancelled_fetches.discard(id)
                self.transport.release_fetched(id)
            else:
                self._hand_off(StartRequest(request, tensors))
        return progressed

    def _local_wait_level(self) -> int:
        if self.transport.busy:
            return WAIT_BUSY
        if self._prefills or self._reads:
            return WAIT_ROOM
        return WAIT_IDLE

    # Shutdown before `ClusterPeers` exits without entering the loop or lockstep stop votes.
    def _wait_for_peers(self) -> tuple[bool, list[Message]]:
        early: list[Message] = []
        connected = False
        while not connected and not any(isinstance(m, Shutdown) for m in early):
            for message in self.transport.receive(1.0):
                if isinstance(message, ClusterPeers):
                    self.transport.connect(message.peers)
                    connected = True
                else:
                    early.append(message)
        return connected, early

    def _cancel_queued(self, id: int) -> bool:
        for index, prefill in enumerate(self._prefills):
            if prefill.id == id:
                del self._prefills[index]
                return True
        if id in self._reading or any(request.id == id for request in self._reads):
            self._cancelled_fetches.add(id)
            return True
        return False

    def _refuse(self, id: int, error: ValueError) -> None:
        self.transport.tell_router(RequestRejected(id, self.name, str(error)))

    # Returns True once the prefill leaves the queue, whether admitted or refused.
    def _admit_prefill(self, prefill: Prefill) -> bool:
        try:
            nbytes = self.backend.export_bytes(prefill.length)
            reserved = self.transport.reserve_export(prefill.id, nbytes)
        except ValueError as error:
            self._refuse(prefill.id, error)
            return True
        if reserved:
            self._hand_off(prefill)
        return reserved

    # Oversized caches raise and fail the worker rather than rejecting: an unread export would pin
    # the exporter's pool range forever.
    def _start_fetch(self, request: Generate) -> bool:
        assert request.cache is not None
        cache = request.cache
        if not self.transport.start_fetch(request.id, cache.worker, cache.tensors):
            return False
        self._reading[request.id] = request
        return True

    def _dispatch_events(
        self,
        events: Events,
        *,
        ready: "torch.cuda.Event | None" = None,
        stage_exports: bool = True,
    ) -> None:
        # Send `mapped` before `tokens` on the single router socket so stage ordering holds.
        for id, error in events.rejected:
            self.transport.release_export(id)
            self.transport.release_fetched(id, ready=ready)
            self.transport.tell_router(RequestRejected(id, self.name, error))
        for id in events.released:
            self.transport.release_fetched(id, ready=ready)
        for id in events.released_exports:
            if id in self._cancelled_exports:
                self._cancelled_exports.discard(id)
                self.transport.release_export(id, ready=ready)
        for id in events.mapped:
            self.transport.tell_router(TransferStage(id, "mapped"))
            self.transport.release_fetched(id, ready=ready)
        for tokens in events.tokens:
            self.transport.tell_router(tokens)
            if tokens.done:
                self.transport.release_fetched(tokens.id, ready=ready)
        if stage_exports:
            for id, tensors in events.exports:
                if id in self._cancelled_exports:
                    self._cancelled_exports.discard(id)
                    self.transport.release_export(id, ready=ready)
                else:
                    self.transport.stage_export(id, tensors, ready=ready)


# Admits from the head, looking past at most _POOL_SCAN entries that don't fit yet, and keeps the
# rest in order. `admit` returns True once an entry leaves the queue.
def _admit[T](pending: deque[T], admit: Callable[[T], bool]) -> bool:
    admitted = False
    skipped = 0
    kept: deque[T] = deque()
    while pending:
        item = pending.popleft()
        if admit(item):
            admitted = True
            continue
        kept.append(item)
        skipped += 1
        if skipped >= _POOL_SCAN:
            break
    if kept:
        pending.extendleft(reversed(kept))
    return admitted


def run(worker: WorkerConfig, build: Callable[[ExitStack], WorkerServer]) -> None:
    try:
        with ExitStack() as stack:
            build(stack).serve()
    except BaseException:
        # Use a fresh mailbox in case the worker's transport failed to initialize.
        mailbox = Mailbox()
        try:
            mailbox.send(worker.router, WorkerFailed(worker.name, traceback.format_exc()))
        finally:
            mailbox.close(linger=5.0)
        raise


@runtime_checkable
class HasWorkerConfig(Protocol):
    @property
    def worker(self) -> WorkerConfig: ...


def serve_worker[S: HasWorkerConfig](
    settings_type: type[S],
    build: Callable[[S, torch.device, ExitStack], WorkerBackend],
    device: torch.device | None = None,
) -> None:
    # Launcher passes worker JSON settings through an inherited `/dev/fd/<n>` descriptor (or temp
    # file) rather than CLI flags to avoid exposing settings in argv or hitting argv limits.
    settings = msgspec.json.decode(Path(sys.argv[1]).read_bytes(), type=settings_type)

    def make(stack: ExitStack) -> WorkerServer:
        target = torch.device("cuda") if device is None else device
        transport = WorkerTransport(settings.worker, target)
        stack.callback(transport.close)
        return WorkerServer(transport, build(settings, target, stack))

    run(settings.worker, make)
