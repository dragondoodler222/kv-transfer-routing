# Non-blocking worker transport combining a ZeroMQ Mailbox and a NIXL-registered transfer buffer.
# Each worker pre-allocates one GPU (or CPU) byte buffer and registers it once with NIXL at
# startup, sub-allocating byte slices via NIXLBufferAllocator.
# - Exporting side: reserve_export -> stage_export (async CUDA copy) -> poll_staged_exports ->
#   reclaim_pool (freed once the reader's NIXL completion notification arrives).
# - Reading side: start_fetch (NIXL READ) -> poll_fetches (zero-copy tensor views into the pool) ->
#   release_fetched -> reclaim_pool (freed once GPU mapping finishes reading the views).

import os
import time
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext, suppress
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import torch
from jaxtyping import UInt8
from torch import Tensor

from kvrelay.cluster.messages import (
    Mailbox,
    MemoryRegion,
    Message,
    TensorSpec,
    TransferStats,
    WorkerHello,
)
from kvrelay.cluster.pool import ALIGNMENT, NIXLBufferAllocator, aligned, layout_bytes
from kvrelay.cluster.settings import WorkerConfig


class KVTransport(Protocol):
    def metadata(self) -> bytes: ...

    def connect(self, metadata: bytes) -> str: ...

    def read(
        self, peer: str, source: MemoryRegion, destination: MemoryRegion, notification: bytes
    ) -> object: ...

    def done(self, handle: object) -> bool: ...

    def finish(self, handle: object) -> float | None: ...

    def notifications(self) -> list[bytes]: ...

    def close(self) -> None: ...


# Pool is registered once (pinning per transfer is too slow). Set KVRELAY_UCX_ERROR_HANDLING=none
# on Modal containers lacking /sys/class/net so UCX falls back to shm/CUDA IPC.
class NIXLTransport:
    def __init__(self, name: str, pool: UInt8[Tensor, " bytes"]) -> None:
        from nixl._api import nixl_agent, nixl_agent_config  # pyright: ignore[reportMissingImports]

        config = nixl_agent_config(backends=[], capture_telemetry=True)
        self.agent: Any = nixl_agent(name, config)
        params = {}
        if mode := os.environ.get("KVRELAY_UCX_ERROR_HANDLING"):
            params["ucx_error_handling_mode"] = mode
        self.agent.create_backend("UCX", params)
        self._pool = pool
        self._registered = self.agent.register_memory(pool)

    def metadata(self) -> bytes:
        return self.agent.get_agent_metadata()

    def connect(self, metadata: bytes) -> str:
        name = self.agent.add_remote_agent(metadata)
        return name.decode() if isinstance(name, bytes) else name

    def read(
        self, peer: str, source: MemoryRegion, destination: MemoryRegion, notification: bytes
    ) -> object:
        local = self.agent.get_xfer_descs(
            [(destination.address, destination.nbytes, destination.device)], destination.memory
        )
        remote = self.agent.get_xfer_descs(
            [(source.address, source.nbytes, source.device)], source.memory
        )
        handle = self.agent.initialize_xfer("READ", local, remote, peer, notification)
        if self.agent.transfer(handle) == "ERR":
            with suppress(Exception):
                self.agent.release_xfer_handle(handle)
            raise RuntimeError(f"NIXL couldn't post a read from {peer}")
        return handle

    def done(self, handle: object) -> bool:
        state = self.agent.check_xfer_state(handle)
        if state == "ERR":
            with suppress(Exception):
                self.agent.release_xfer_handle(handle)
            raise RuntimeError("a NIXL read failed")
        return state == "DONE"

    def finish(self, handle: object) -> float | None:
        try:
            telemetry = self.agent.get_xfer_telemetry(handle)
        except Exception:
            return None
        finally:
            self.agent.release_xfer_handle(handle)
        return telemetry.xferDuration / 1e6

    def notifications(self) -> list[bytes]:
        notes: list[bytes] = []
        for from_peer in self.agent.get_new_notifs().values():
            notes += from_peer
        return notes

    def close(self) -> None:
        with suppress(Exception):
            self.agent.deregister_memory(self._registered)


@dataclass(slots=True, eq=False)
class PendingFetch:
    id: int
    peer: str
    tensors: list[TensorSpec]
    offset: int
    nbytes: int
    handle: object
    posted: float


# Keep source tensors alive until the async copy completes so the engine doesn't reuse them.
@dataclass(slots=True, eq=False)
class StagedExport:
    id: int
    specs: list[TensorSpec]
    copied: "torch.cuda.Event | None"
    tensors: Mapping[str, Tensor]


class WorkerTransport:
    def __init__(
        self,
        worker: WorkerConfig,
        device: torch.device,
        transport: Callable[[str, UInt8[Tensor, " bytes"]], KVTransport] = NIXLTransport,
    ) -> None:
        self.worker = worker
        self.name = worker.name
        self._mailbox = Mailbox(worker.bind)
        self.device = device
        kv_transport: KVTransport | None = None
        try:
            # NIXL requires at least one byte to register even for workers that move no caches.
            self.pool: UInt8[Tensor, " bytes"] = torch.empty(
                max(worker.pool_bytes, 1), dtype=torch.uint8, device=device
            )
            # Read the concrete device index from the allocated tensor (bare "cuda" has index None).
            memory: Literal["VRAM", "DRAM"] = "VRAM" if device.type == "cuda" else "DRAM"
            self._region = MemoryRegion(
                self.pool.data_ptr(), worker.pool_bytes, self.pool.device.index or 0, memory
            )
            self._ranges = NIXLBufferAllocator(worker.pool_bytes)
            kv_transport = transport(worker.name, self.pool)
            self._transport = kv_transport
            self._copies = torch.cuda.Stream(device) if device.type == "cuda" else None
        except BaseException:
            if kv_transport is not None:
                kv_transport.close()
            self._mailbox.close()
            raise
        self._peers: dict[str, tuple[str, MemoryRegion]] = {}
        self._exports: dict[int, tuple[int, int]] = {}
        self._staging: dict[int, StagedExport] = {}
        self._fetches: list[PendingFetch] = []
        self._held: dict[int, int] = {}
        self._dropped: list[tuple[int, torch.cuda.Event | None]] = []

    def hello(self) -> WorkerHello:
        return WorkerHello(
            self.name,
            self.worker.pool,
            self.worker.address,
            self._transport.metadata(),
            self._region,
        )

    def connect(self, peers: list[WorkerHello]) -> None:
        for peer in peers:
            if peer.worker != self.name and peer.region.nbytes:
                self._peers[peer.worker] = (self._transport.connect(peer.agent), peer.region)

    def tell_router(self, message: Message) -> None:
        self._mailbox.send(self.worker.router, message)

    def receive(self, timeout: float = 0.0) -> list[Message]:
        return self._mailbox.receive(timeout)

    def wake(self) -> None:
        self._mailbox.wake()

    def current_event(self) -> "torch.cuda.Event | None":
        return self._event()

    def reserve_export(self, id: int, nbytes: int) -> bool:
        if id in self._exports:
            raise RuntimeError(f"export {id} already has room in {self.name}'s pool")
        if nbytes <= 0:
            raise ValueError(f"export {id} must be non-empty, got {nbytes} bytes")
        self._check_fits(nbytes)
        start = self._ranges.alloc(nbytes)
        if start is None:
            return False
        self._exports[id] = start, nbytes
        return True

    def _free(self, offset: int, wait: "torch.cuda.Event | None") -> None:
        if wait is None or wait.query():
            self._ranges.free(offset)
        else:
            self._dropped.append((offset, wait))

    def release_export(self, id: int, *, ready: "torch.cuda.Event | None" = None) -> None:
        staging = self._staging.pop(id, None)
        entry = self._exports.pop(id, None)
        if entry is None:
            return
        self._free(entry[0], staging.copied if staging is not None else ready)

    def has_export(self, id: int) -> bool:
        return id in self._exports

    def stage_export(
        self, id: int, tensors: Mapping[str, Tensor], *, ready: "torch.cuda.Event | None" = None
    ) -> None:
        if id in self._staging:
            raise RuntimeError(f"export {id} is already staged in {self.name}'s pool")
        start, reserved = self._exports[id]
        if layout_bytes(tensor.nbytes for tensor in tensors.values()) > reserved:
            raise RuntimeError(f"export {id} outgrew the {reserved} bytes reserved for it")
        specs: list[TensorSpec] = []
        offset = start
        with self._on_copies(ready):
            for name, tensor in tensors.items():
                if self._copies is not None and tensor.is_cuda:
                    tensor.record_stream(self._copies)
                flat = tensor.contiguous().flatten().view(torch.uint8)
                if self._copies is not None and flat.is_cuda:
                    flat.record_stream(self._copies)
                self.pool[offset : offset + tensor.nbytes].copy_(flat)
                dtype = str(tensor.dtype).removeprefix("torch.")
                specs.append(TensorSpec(name, dtype, list(tensor.shape), offset, tensor.nbytes))
                offset += aligned(tensor.nbytes)
            copied = self._event(self._copies)
        self._staging[id] = StagedExport(id, specs, copied, tensors)

    def poll_staged_exports(self) -> list[tuple[int, list[TensorSpec]]]:
        ready, pending = _partition(list(self._staging.values()), lambda s: s.copied)
        self._staging = {staging.id: staging for staging in pending}
        return [(staging.id, staging.specs) for staging in ready]

    def reclaim_pool(self) -> list[int]:
        reclaimed: list[int] = []
        for note in self._transport.notifications():
            id = int(note)
            entry = self._exports.pop(id, None)
            if entry is not None:
                self._ranges.free(entry[0])
                reclaimed.append(id)
        done, self._dropped = _partition(self._dropped, lambda dropped: dropped[1])
        for offset, _ in done:
            self._ranges.free(offset)
        return reclaimed

    # One NIXL READ spans the export's whole byte range, padding included.
    def start_fetch(self, id: int, peer: str, tensors: list[TensorSpec]) -> bool:
        if not tensors:
            raise ValueError(f"export {id} from {peer} holds no tensors")
        if id in self._held or any(fetch.id == id for fetch in self._fetches):
            raise RuntimeError(f"{self.name} is already reading or holding cache {id}")
        agent, region = self._peers[peer]
        low = min(spec.offset for spec in tensors)
        high = max(spec.offset + spec.nbytes for spec in tensors)
        nbytes = high - low
        if low < 0 or nbytes <= 0 or high > region.nbytes:
            raise ValueError(
                f"export {id} from {peer} spans [{low}, {high}) outside peer region {region.nbytes}"
            )
        self._check_fits(nbytes)
        offset = self._ranges.alloc(nbytes)
        if offset is None:
            return False
        source = MemoryRegion(region.address + low, nbytes, region.device, region.memory)
        destination = MemoryRegion(
            self._region.address + offset, nbytes, self._region.device, self._region.memory
        )
        posted = time.perf_counter()
        try:
            handle = self._transport.read(agent, source, destination, str(id).encode())
        except BaseException:
            self._ranges.free(offset)
            raise
        specs = [
            TensorSpec(s.name, s.dtype, s.shape, s.offset - low + offset, s.nbytes) for s in tensors
        ]
        self._fetches.append(PendingFetch(id, peer, specs, offset, nbytes, handle, posted))
        return True

    # Swap `_fetches` before polling so errors never leave a released handle for `close()`.
    def poll_fetches(self) -> list[tuple[int, dict[str, Tensor], TransferStats]]:
        result: list[tuple[int, dict[str, Tensor], TransferStats]] = []
        pending = self._fetches
        reading: list[PendingFetch] = []
        self._fetches = reading
        for index, fetch in enumerate(pending):
            try:
                if not self._transport.done(fetch.handle):
                    reading.append(fetch)
                    continue
                seconds = time.perf_counter() - fetch.posted
                wire = self._transport.finish(fetch.handle)
            except BaseException:
                # Both `done` and `finish` already released this handle, so keep only unchecked
                # fetches for `close()`.
                reading.extend(pending[index + 1 :])
                raise
            transfer = TransferStats(fetch.peer, fetch.nbytes, seconds, wire)
            self._held[fetch.id] = fetch.offset
            result.append((fetch.id, {s.name: self._view(s) for s in fetch.tensors}, transfer))
        return result

    # Defer freeing until the engine's current-stream work passes so later reads can't overwrite it.
    def release_fetched(self, id: int, *, ready: "torch.cuda.Event | None" = None) -> None:
        offset = self._held.pop(id, None)
        if offset is not None:
            self._free(offset, self._event() if ready is None else ready)

    # Compare against the aligned size so borderline requests fail instead of waiting forever.
    def _check_fits(self, nbytes: int) -> None:
        if max(ALIGNMENT, aligned(nbytes)) > self._ranges.size:
            size = self._ranges.size
            raise ValueError(f"{nbytes} bytes can't fit {self.name}'s {size}-byte pool")

    @property
    def busy(self) -> bool:
        return bool(self._staging or self._fetches)

    @property
    def used_bytes(self) -> int:
        return self._ranges.used

    # Order pool copies after work already queued on the engine's current stream (or `ready`).
    def _on_copies(self, ready: "torch.cuda.Event | None" = None) -> AbstractContextManager[object]:
        if self._copies is None:
            return nullcontext()
        if ready is not None:
            self._copies.wait_event(ready)
        else:
            self._copies.wait_stream(torch.cuda.current_stream(self.device))
        return torch.cuda.stream(self._copies)

    def _event(self, stream: torch.cuda.Stream | None = None) -> "torch.cuda.Event | None":
        if self._copies is None:
            return None
        if stream is None:
            stream = torch.cuda.current_stream(self.device)
        event = torch.cuda.Event()
        event.record(stream)
        return event

    def _view(self, spec: TensorSpec) -> Tensor:
        data = self.pool[spec.offset : spec.offset + spec.nbytes]
        return data.view(getattr(torch, spec.dtype)).view(spec.shape)

    def close(self) -> None:
        for fetch in self._fetches:
            with suppress(Exception):
                self._transport.finish(fetch.handle)
        self._fetches.clear()
        with suppress(Exception):
            self._transport.close()
        self._mailbox.close()


def _partition[T](
    items: list[T], event: Callable[[T], "torch.cuda.Event | None"]
) -> tuple[list[T], list[T]]:
    done: list[T] = []
    left: list[T] = []
    for item in items:
        recorded = event(item)
        if recorded is None or recorded.query():
            done.append(item)
        else:
            left.append(item)
    return done, left
