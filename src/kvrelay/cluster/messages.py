# Control-plane wire messages and ZeroMQ Mailbox shared between the router and workers.
# Bulk KV tensors move directly between workers over NIXL RDMA/IPC, so these msgpack messages
# carry only small metadata (request prompts, buffer byte offsets, stage updates, and tokens).

import math
import os
import threading
from collections.abc import Sequence
from contextlib import suppress
from typing import TYPE_CHECKING, Any, Literal

import msgspec
import zmq

from kvrelay.alignment import TokenAlignment
from kvrelay.routes import Route

if TYPE_CHECKING:
    from resin import SamplingParams

# Resin represents token counts and token ids as u32.
MAX_U32 = (1 << 32) - 1


def check_token_ids(ids: Sequence[Any], label: str = "token ids") -> None:
    if not ids:
        return
    if not all(type(token) is int for token in ids):
        raise ValueError(f"{label} must be integers in [0, {MAX_U32}]")
    if min(ids) < 0 or max(ids) > MAX_U32:
        raise ValueError(f"{label} must be in [0, {MAX_U32}]")


class TensorSpec(msgspec.Struct, frozen=True):
    name: str
    dtype: str
    shape: list[int]
    offset: int
    nbytes: int


class TokenScore(msgspec.Struct, frozen=True):
    logprob: float
    top_logprobs: list[tuple[int, float]] = []


class Sampling(msgspec.Struct, frozen=True, omit_defaults=True):
    max_tokens: int
    temperature: float = 0.0
    stop_ids: list[int] = []

    # Zero tokens is for requests that only score their prompt. Router.check refuses it for clients.
    def check(self) -> None:
        if type(self.max_tokens) is not int or not 0 <= self.max_tokens <= MAX_U32:
            raise ValueError(f"max_tokens must be in [0, {MAX_U32}], got {self.max_tokens}")
        for token in self.stop_ids:
            if type(token) is not int or not 0 <= token <= MAX_U32:
                raise ValueError(f"stop token ids must be in [0, {MAX_U32}]")
        if isinstance(self.temperature, bool) or not (
            math.isfinite(self.temperature) and self.temperature >= 0
        ):
            raise ValueError("the temperature must be a finite number at least 0")

    # `scores` asks for each prompt token's logprob and the top choice at its position.
    def params(self, *, scores: bool = False) -> "SamplingParams":
        from resin import SamplingParams

        self.check()
        return SamplingParams(
            max_output_tokens=self.max_tokens,
            temperature=self.temperature,
            stop_token_ids=self.stop_ids,
            prompt_logprobs=scores,
            prompt_top_logprobs=1 if scores else 0,
        )


# --- Startup handshake ---


class MemoryRegion(msgspec.Struct, frozen=True):
    address: int
    nbytes: int
    device: int
    memory: Literal["VRAM", "DRAM"] = "VRAM"


class WorkerHello(msgspec.Struct, frozen=True, tag=True):
    worker: str
    pool: str
    address: str
    agent: bytes
    region: MemoryRegion


class ClusterPeers(msgspec.Struct, frozen=True, tag=True):
    peers: list[WorkerHello]


# --- Router -> Worker commands ---


class Prefill(msgspec.Struct, frozen=True, tag=True):
    id: int
    prompt: list[int]
    length: int
    cache_salt: str | None = None


class Generate(msgspec.Struct, frozen=True, tag=True):
    id: int
    prompt: list[int]
    sampling: Sampling
    route: Route
    mapper: str | None = None
    aligned: TokenAlignment | None = None
    cache: "ExportReady | None" = None
    cache_salt: str | None = None
    # Scores prompt[score_from:] and returns them with the last Tokens.
    score_from: int | None = None

    @property
    def carried_tokens(self) -> int:
        return self.aligned.ncaptured_tokens if self.aligned is not None else len(self.prompt) - 1


class Cancel(msgspec.Struct, frozen=True, tag=True):
    id: int


class MetricsRequest(msgspec.Struct, frozen=True, tag=True):
    pass


class Shutdown(msgspec.Struct, frozen=True, tag=True):
    pass


# --- Worker -> Router replies ---


class ExportReady(msgspec.Struct, frozen=True, tag=True):
    id: int
    worker: str
    tensors: list[TensorSpec]


# `seconds` is wall time until polled, and `wire_seconds` is NIXL telemetry when available.
class TransferStats(msgspec.Struct, frozen=True):
    peer: str
    nbytes: int
    seconds: float
    wire_seconds: float | None = None


class TransferStage(msgspec.Struct, frozen=True, tag=True):
    id: int
    stage: Literal["fetched", "mapped"]
    transfer: TransferStats | None = None


class Tokens(msgspec.Struct, frozen=True, tag=True, omit_defaults=True):
    id: int
    tokens: list[int]
    done: bool
    prompt_scores: list[TokenScore] | None = None


class WorkerMetrics(msgspec.Struct, frozen=True, tag=True):
    worker: str
    metrics: dict[str, Any]


class RequestRejected(msgspec.Struct, frozen=True, tag=True):
    id: int
    worker: str
    error: str


class WorkerFailed(msgspec.Struct, frozen=True, tag=True):
    worker: str
    error: str


type Message = (
    WorkerHello
    | ClusterPeers
    | Generate
    | Prefill
    | Cancel
    | ExportReady
    | Tokens
    | TransferStage
    | MetricsRequest
    | WorkerMetrics
    | RequestRejected
    | WorkerFailed
    | Shutdown
)

_encoder = msgspec.msgpack.Encoder()
_decoder = msgspec.msgpack.Decoder(Message)


def encode(message: Message) -> bytes:
    return _encoder.encode(message)


def decode(data: bytes) -> Message:
    return _decoder.decode(data)


# Setting IPV6=1 lets tcp://* accept both IPv4 and IPv6 (libzmq >=4.2 falls back to IPv4 on
# EAFNOSUPPORT).
class Mailbox:
    def __init__(self, bind: str | None = None) -> None:
        self._context = zmq.Context()
        # Don't let messages queued for dead peers block close.
        self._context.setsockopt(zmq.LINGER, 0)
        # Disable ZMQ's 1000-message high-water mark so router and worker sends cannot deadlock
        # each other. Queue memory is bounded by in-flight requests instead.
        self._context.setsockopt(zmq.SNDHWM, 0)
        self._context.setsockopt(zmq.RCVHWM, 0)
        self._inbox: zmq.Socket[bytes] | None = None
        self._poller: zmq.Poller | None = None
        self._wake_lock = threading.Lock()
        self._wake_r: int | None = None
        self._wake_w: int | None = None
        if bind is not None:
            try:
                self._inbox = self._context.socket(zmq.PULL)
                self._inbox.setsockopt(zmq.IPV6, 1)
                self._inbox.bind(bind)
                self._wake_r, self._wake_w = os.pipe()
                os.set_blocking(self._wake_r, False)
                os.set_blocking(self._wake_w, False)
                self._poller = zmq.Poller()
                self._poller.register(self._inbox, zmq.POLLIN)
                self._poller.register(self._wake_r, zmq.POLLIN)
            except BaseException:
                self._close_wake()
                self._context.destroy(linger=0)
                raise
        self._outboxes: dict[str, zmq.Socket[bytes]] = {}

    def _close_wake(self) -> None:
        with self._wake_lock:
            for attr in ("_wake_r", "_wake_w"):
                fd = getattr(self, attr, None)
                if fd is not None:
                    setattr(self, attr, None)
                    with suppress(OSError):
                        os.close(fd)

    # Thread-safe wakeup for a blocking receive() poll (e.g. HTTP submit or backend events).
    def wake(self) -> None:
        with self._wake_lock:
            fd = self._wake_w
            if fd is not None:
                with suppress(OSError):
                    os.write(fd, b"\x01")

    def send(self, address: str, message: Message) -> None:
        outbox = self._outboxes.get(address)
        if outbox is None:
            outbox = self._context.socket(zmq.PUSH)
            outbox.setsockopt(zmq.IPV6, 1)
            outbox.connect(address)
            self._outboxes[address] = outbox
        outbox.send(encode(message), zmq.NOBLOCK)

    # Round sub-ms waits up so poll() doesn't busy-spin (ZMQ expects integer ms, and -1 blocks).
    def receive(self, timeout: float = 0.0) -> list[Message]:
        assert self._inbox is not None
        messages: list[Message] = []
        if timeout > 0:
            assert self._poller is not None
            events = dict(self._poller.poll(math.ceil(timeout * 1000)))
            if self._wake_r is not None and self._wake_r in events:
                with suppress(OSError):
                    while os.read(self._wake_r, 4096):
                        pass
            if self._inbox not in events:
                return messages
        while True:
            try:
                data = self._inbox.recv(zmq.NOBLOCK)
            except zmq.Again:
                break
            messages.append(decode(data))
        return messages

    def close(self, linger: float = 0.0) -> None:
        self._close_wake()
        self._context.destroy(linger=int(linger * 1000))
