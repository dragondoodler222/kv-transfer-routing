import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cluster.fakes import TOKEN_BYTES, local_worker, receive
from experiments.serving.cluster import Terminated
from experiments.serving.serve import serve, serve_until_stopped
from helpers import id_tokenizer
from kvrelay.alignment import TokenAlignment
from kvrelay.cluster.dense import DenseBackend
from kvrelay.cluster.frontend import MAX_BODY_BYTES, MAX_REPLY_SECONDS, Frontend, UnavailableError
from kvrelay.cluster.messages import (
    ExportReady,
    Generate,
    Mailbox,
    MemoryRegion,
    Prefill,
    RequestRejected,
    Sampling,
    Shutdown,
    TensorSpec,
    Tokens,
    TransferStage,
    WorkerHello,
    WorkerMetrics,
    check_token_ids,
)
from kvrelay.cluster.router import RoutePlan, Router, RouterRequest, Timeline
from kvrelay.cluster.server import (
    WAIT_BUSY,
    WAIT_IDLE,
    WAIT_ROOM,
    Events,
    SingleRankBackend,
    WorkerServer,
)
from kvrelay.engine import PREFILL
from kvrelay.engine.relay import Relay, Ticket
from kvrelay.kvcache import SequenceKV
from kvrelay.routes import Route
from kvrelay.text import ModelText
from tests.engine.fake_runner import FakeRunner

CONTEXT = 16


class FakeRelay:
    def __init__(self) -> None:
        self.tickets: list[Ticket] = []
        self.exports: list[Ticket] = []
        self.carried: list[SequenceKV] = []

    @property
    def busy(self) -> bool:
        return bool(self.tickets or self.exports)

    def submit(self, ticket: Ticket) -> Ticket:
        if len(ticket.prompt) > CONTEXT:
            raise ValueError("the prompt exceeds the context")
        self.tickets.append(ticket)
        return ticket

    def export(self, prompt: list[int], length: int, cache_salt: str | None = None) -> Ticket:
        if len(prompt) > CONTEXT:
            raise ValueError("the prompt exceeds the context")
        export = Ticket(prompt, Route.SOURCE, PREFILL, export_length=length)
        self.exports.append(export)
        return export

    def cancel(self, ticket: Ticket) -> bool:
        for group in (self.tickets, self.exports):
            for index, pending in enumerate(group):
                if pending is ticket:
                    group.pop(index)
                    ticket.done = True
                    ticket.carried = None
                    return True
        return False

    def step(self) -> list[Ticket]:
        exports, self.exports = self.exports, []
        for export in exports:
            assert export.export_length is not None
            kv = (
                torch.arange(export.export_length, dtype=torch.float32)[None, :, None, None]
                .expand(1, -1, 1, 4)
                .contiguous()
            )
            export.exported = SequenceKV.from_features(kv)
        done, self.tickets = self.tickets, []
        for ticket in done:
            start = ticket.prompt[-1]
            if ticket.carried is not None:
                kv = ticket.carried.load(torch.device("cpu"))
                self.carried.append(kv)
                start = int(kv.keys[0, :, 0, 0].sum())
                ticket.mapped, ticket.carried = True, None
            count = ticket.sampling.max_output_tokens or 0
            ticket.tokens += list(range(start, start + count))
            ticket.lease = SimpleNamespace(done=True)  # pyright: ignore[reportAttributeAccessIssue]
            ticket.done = True
        return done

    def metrics(self) -> dict[Route, Any]:
        return {}

    def runtime_stats(self) -> dict[Route, dict[str, Any]]:
        return {}


class _StubBackend(SingleRankBackend):
    def __init__(self, *, bytes_per_token: int = 0, stop_after: int = 1) -> None:
        self.bytes_per_token = bytes_per_token
        self.stop_after = stop_after
        self.admitted: list[int] = []
        self.generated = 0
        self.stop_calls = 0

    @property
    def busy(self) -> bool:
        return False

    def generate(self, request: Generate, cache: object) -> None:
        self.generated += 1

    def export_bytes(self, length: int) -> int:
        return length * self.bytes_per_token

    def prefill(self, request: Prefill) -> None:
        self.generated += 1
        self.admitted.append(request.id)

    def step(self) -> Events:
        return Events()

    def stop(self, told: bool, wait_level: int) -> bool:
        if self.stop_after > 1:
            self.stop_calls += 1
            return self.stop_calls >= self.stop_after
        return told

    def metrics(self) -> dict[str, object]:
        return {}


def _worker(
    sockets: Path,
    name: str,
    pool: str,
    router: str,
    pool_bytes: int = 1 << 16,
    backend: Any = None,
) -> WorkerServer:
    if backend is None:
        backend = DenseBackend(FakeRelay(), export_kv_bytes_per_token=2 * TOKEN_BYTES)
    return local_worker(sockets, name, pool, router, backend, pool_bytes)


@pytest.fixture
def router(sockets: Path) -> Iterator[Router]:
    address = f"ipc://{sockets / 'router'}"
    plans = {
        "target": RoutePlan("decode"),
        "transfer": RoutePlan("decode", Route.TRANSFER, "ridge", prefill="prefill", maps=True),
    }
    r = Router(address, plans)
    workers = [
        _worker(sockets, "prefill-0", "prefill", address),
        _worker(sockets, "decode-0", "decode", address),
    ]
    threads = [threading.Thread(target=w.serve, daemon=True) for w in workers]
    for t in threads:
        t.start()
    r.start(2, timeout=30.0)
    yield r
    r.shutdown()
    for t, w in zip(threads, workers, strict=True):
        t.join(timeout=10)
        assert not t.is_alive()
        w.transport.close()


def _frontend(router: Router) -> Frontend:
    text = ModelText(id_tokenizer(), [0])
    return Frontend(
        router,
        {Route.SOURCE: text, Route.TARGET: text},
        {"target": Route.TARGET, "transfer": Route.TARGET},
        {},
        token="secret",
    )


@pytest.fixture
def served_frontend(router: Router) -> Iterator[tuple[Frontend, ThreadingHTTPServer, str]]:
    frontend = _frontend(router)
    server = frontend.http_server("127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield frontend, server, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        frontend.close()


def _post(url: str, body: object, token: str = "secret") -> tuple[int, dict[str, Any]]:
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
    req = urllib.request.Request(f"{url}/generate", json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as err:
        return err.code, json.load(err)


def _is_healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=30) as resp:
            status, ok = resp.status, json.load(resp)["ok"]
    except urllib.error.HTTPError as err:
        status, ok = err.code, json.load(err)["ok"]
    assert status == (200 if ok else 503)
    return ok


class Gate:
    def __init__(self, router: Router, monkeypatch: pytest.MonkeyPatch) -> None:
        self.held, self.sent = threading.Event(), threading.Event()
        self.failure: Exception | None = None
        self.routes: list[str] = []
        self._poll, self._generate = router.poll, router.generate
        monkeypatch.setattr(router, "poll", self.poll)
        monkeypatch.setattr(router, "generate", self.generate)

    def poll(self, timeout: float = 0.0) -> list[int]:
        if self.failure is not None:
            raise self.failure
        if self.held.is_set():
            time.sleep(max(timeout, 0.001))
            return []
        return self._poll(timeout)

    def generate(self, request: RouterRequest, **kwargs: Any) -> int:
        req_id = self._generate(request, **kwargs)
        self.routes.append(request.route)
        self.sent.set()
        return req_id


def _post_later(
    url: str, body: object, replies: list[tuple[int, dict[str, Any]]]
) -> threading.Thread:
    t = threading.Thread(target=lambda: replies.append(_post(url, body)), daemon=True)
    t.start()
    return t


def _hand_workers(sockets: Path, router: str, names: dict[str, str]) -> dict[str, Mailbox]:
    boxes: dict[str, Mailbox] = {}
    for name, pool in names.items():
        addr = f"ipc://{sockets / name}"
        boxes[name] = Mailbox(addr)
        boxes[name].send(router, WorkerHello(name, pool, addr, b"", MemoryRegion(0, 0, 0)))
    return boxes


# 1 KiB messages exceed kernel socket buffers; 5000 exceeds ZeroMQ's default 1000 HWM.
def test_mailboxes_nonblocking_and_negative_timeout(sockets: Path) -> None:
    addresses = [f"ipc://{sockets / 'router'}", f"ipc://{sockets / 'worker'}"]
    mailboxes = [Mailbox(addr) for addr in addresses]
    count, tokens = 5000, list(range(1_000_000, 1_000_250))
    try:
        t0 = time.monotonic()
        assert mailboxes[0].receive(-1.0) == []
        assert time.monotonic() - t0 < 1.0
        for box, peer in zip(mailboxes, reversed(addresses), strict=True):
            for req_id in range(count):
                box.send(peer, Tokens(req_id, tokens, False))
        for box in mailboxes:
            ids = [m.id for m in receive(box, count) if isinstance(m, Tokens)]
            assert ids == list(range(count))
    finally:
        for box in mailboxes:
            box.close()


def test_prefill_pool_backpressure_scan_and_wait_levels(sockets: Path) -> None:
    address = f"ipc://{sockets / 'router'}"
    router_box = Mailbox(address)
    prefill = _worker(sockets, "prefill-0", "prefill", address, pool_bytes=512)
    decode = _worker(sockets, "decode-0", "decode", address)
    sized_backend = _StubBackend(bytes_per_token=512)
    sized = _worker(
        sockets,
        "pool-scan",
        "pool",
        f"ipc://{sockets / 'r_ps'}",
        pool_bytes=2048,
        backend=sized_backend,
    )
    try:
        peers = [prefill.transport.hello(), decode.transport.hello()]
        for w in (prefill, decode):
            w.transport.connect(peers)
        prefill.step_once(
            [
                Prefill(9, list(range(17)), 17),
                Prefill(7, [0, 1, 2, 3], 4),
                Prefill(8, [1, 2, 3, 4], 4),
            ]
        )
        refused, exported = receive(router_box, 2)
        assert isinstance(refused, RequestRejected)
        assert (refused.id, refused.worker) == (9, "prefill-0")
        assert "can't fit" in refused.error
        assert isinstance(exported, ExportReady)
        assert exported.id == 7
        assert [p.id for p in prefill._prefills] == [8]  # pyright: ignore[reportPrivateUsage]
        assert decode.transport.start_fetch(7, "prefill-0", exported.tensors)
        prefill.step_once([])
        [exported2] = receive(router_box, 1)
        assert isinstance(exported2, ExportReady)
        assert exported2.id == 8

        wait_w = _worker(sockets, "wait-0", "decode", address)
        try:
            assert wait_w._local_wait_level() == WAIT_IDLE  # pyright: ignore[reportPrivateUsage]
            wait_w._prefills.append(Prefill(1, [1, 2], 2))  # pyright: ignore[reportPrivateUsage]
            assert wait_w._local_wait_level() == WAIT_ROOM  # pyright: ignore[reportPrivateUsage]
            wait_w.backend.generate(Generate(2, [1], Sampling(1), Route.TARGET), None)
            assert wait_w.backend.wait_level == WAIT_BUSY
        finally:
            wait_w.transport.close()

        # Hold 1024 B so a 4-token (2048 B) head waits while a 2-token (1024 B) follower passes.
        assert sized.transport.reserve_export(1, 1024)
        sized.step_once([Prefill(2, [1, 2, 3, 4], 4), Prefill(3, [1, 2], 2)])
        assert sized_backend.admitted == [3]
        sized.transport.release_export(1)
        sized.transport.release_export(3)
        sized.step_once([])
        assert sized_backend.admitted == [3, 2]
    finally:
        router_box.close()
        for w in (prefill, decode, sized):
            w.transport.close()


def test_routes_requests_and_suffix_alignment(router: Router) -> None:
    native = router.generate(RouterRequest("target", [5, 6, 7], Sampling(3)))
    transfer = router.generate(RouterRequest("transfer", [1, 2, 3, 4, 9], Sampling(2)))
    assert router.in_flight == 2
    finished: set[int] = set()
    for _ in range(1000):
        finished |= set(router.poll(0.05))
        if finished == {native, transfer}:
            break
    assert finished == {native, transfer}
    assert router.timelines[native].tokens == [7, 8, 9]
    assert router.timelines[native].carried_tokens is None
    tl = router.timelines[transfer]
    assert tl.tokens == [6, 7]
    assert (tl.source_tokens, tl.carried_tokens) == (5, 4)
    assert tl.workers == ("prefill-0", "decode-0")
    assert {"exported", "fetched", "mapped"} <= set(tl.stages)
    assert tl.stages["mapped"] <= tl.token_times[0]
    assert tl.transfer is not None
    assert (tl.transfer.peer, tl.transfer.nbytes) == ("prefill-0", 256 + 4 * 4 * 4)
    assert set(router.report(timeout=10.0)) == {"prefill-0", "decode-0"}
    assert router.load == {"prefill-0": 0, "decode-0": 0}
    assert router.in_flight == 0

    prompt = [1, 2, 3, 4, 5, 6]
    req_id = router.generate(
        RouterRequest("transfer", prompt, Sampling(2), aligned=TokenAlignment.identity(prompt, 3))
    )
    while router.in_flight:
        router.poll(0.01)
    suffix_tl = router.timelines[req_id]
    assert suffix_tl.error is None
    assert suffix_tl.carried_tokens == 3
    assert len(suffix_tl.tokens) == 2


def test_frontend_http_validation_and_all_or_nothing_submit(
    router: Router,
    served_frontend: tuple[Frontend, ThreadingHTTPServer, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, server, url = served_frontend
    status, reply = _post(url, {"tokens": [1, 2, 3, 4, 9], "max_tokens": 2})
    assert status == 200
    assert reply["routes"]["target"]["tokens"] == [9, 10]
    assert reply["routes"]["transfer"]["tokens"] == [6, 7]
    assert reply["routes"]["target"]["finish"] == "length"
    assert reply["routes"]["target"]["prompt_tokens"] == 5
    status, reply = _post(url, {"tokens": list(range(1, CONTEXT + 2))})
    assert status == 400
    assert "exceeds the context" in reply["error"]
    assert _post(url, {"tokens": [1, 2], "max_tokens": 1})[1]["routes"]["target"]["tokens"] == [2]
    assert _post(url, {"tokens": [1]}, token="wrong")[0] == 401
    for body in (
        {"tokens": [1], "routes": ["nope"]},
        {"tokens": [1], "max_tokens": True},
        {"tokens": [1], "temperature": float("nan")},
        {"tokens": [1], "temperature": -1.0},
        [1, 2],
        {"prompt": "\u0000{}\u0000 1 2"},
        {"messages": [{"role": "user", "content": "a\u0000b"}]},
        {"messages": [{"role": "user", "content": ["1"]}]},
        {"tokens": [1, 2], "timeout": 0},
        {"tokens": [1, 2], "timeout": -1},
        {"tokens": [1, 2], "timeout": MAX_REPLY_SECONDS + 1},
    ):
        assert _post(url, body)[0] == 400, body
    assert _is_healthy(url)
    for length, code in ((str(MAX_BODY_BYTES + 1), 413), ("-1", 400), ("many", 400), (None, 411)):
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
        conn.putrequest("POST", "/generate")
        if length is not None:
            conn.putheader("Content-Length", length)
        conn.endheaders()
        assert conn.getresponse().status == code
        conn.close()

    gate = Gate(router, monkeypatch)
    status, reply = _post(url, {"tokens": [7], "max_tokens": 1})
    assert status == 400
    assert "a transfer maps at least one token" in reply["error"]
    assert gate.routes == []
    status, reply = _post(url, {"tokens": [7], "routes": ["target"], "max_tokens": 1})
    assert reply["routes"]["target"]["tokens"] == [7]
    assert gate.routes == ["target"]


def test_frontend_timeouts_drain_and_cluster_failure(
    router: Router,
    served_frontend: tuple[Frontend, ThreadingHTTPServer, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = Gate(router, monkeypatch)
    frontend, _, url = served_frontend
    gate.held.set()
    status, reply = _post(url, {"tokens": [1, 2, 3], "routes": ["target"], "timeout": 0.15})
    assert status == 504
    assert "within 0.15 s" in reply["error"]

    drained = threading.Event()
    drainer = threading.Thread(target=lambda: (frontend.drain(), drained.set()), daemon=True)
    drainer.start()
    time.sleep(0.1)
    assert not drained.is_set()
    gate.held.clear()
    assert drained.wait(10)
    drainer.join(10)

    # Fresh frontend for failure propagation check.
    frontend2 = _frontend(router)
    server2 = frontend2.http_server("127.0.0.1", 0)
    threading.Thread(target=server2.serve_forever, daemon=True).start()
    url2 = f"http://127.0.0.1:{server2.server_address[1]}"
    try:
        gate.sent.clear()
        gate.held.set()
        replies: list[tuple[int, dict[str, Any]]] = []
        waiting = _post_later(url2, {"tokens": [1, 2, 3]}, replies)
        assert gate.sent.wait(30)
        gate.failure = RuntimeError("worker decode-0 failed")
        with pytest.raises(UnavailableError, match="the cluster failed") as raised:
            frontend2.wait()
        assert raised.value.__cause__ is gate.failure
        waiting.join(30)
        [(status, reply)] = replies
        assert status == 503
        assert "decode-0 failed" in reply["error"]
        assert _post(url2, {"tokens": [1, 2]})[0] == 503
        assert not _is_healthy(url2)
    finally:
        server2.shutdown()
        frontend2.close()


def test_serve_drain_and_bind_error(
    router: Router,
    served_frontend: tuple[Frontend, ThreadingHTTPServer, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = Gate(router, monkeypatch)
    frontend, _, url = served_frontend
    gate.held.set()
    replies: list[tuple[int, dict[str, Any]]] = []
    first = _post_later(url, {"tokens": [1, 2, 3], "routes": ["target"], "max_tokens": 2}, replies)
    assert gate.sent.wait(30)

    def release_after_drain() -> None:
        while _is_healthy(url):
            time.sleep(0.005)
        refused.append(_post(url, {"tokens": [1, 2]}))
        gate.held.clear()

    refused: list[tuple[int, dict[str, Any]]] = []
    helper = threading.Thread(target=release_after_drain, daemon=True)
    helper.start()
    frontend.drain()
    helper.join(30)
    first.join(30)
    assert replies[0][0] == 200
    assert replies[0][1]["routes"]["target"]["tokens"] == [3, 4]
    assert refused[0][0] == 503
    assert "stopping" in refused[0][1]["error"]

    f2 = _frontend(router)
    monkeypatch.setattr(f2, "wait", lambda: (_ for _ in ()).throw(Terminated("SIGTERM")))
    with pytest.raises(SystemExit, match="at once on SIGTERM"):
        serve_until_stopped(f2, drain=False)
    drained_on_sigterm: list[bool] = []
    orig_drain = f2.drain
    monkeypatch.setattr(
        f2, "drain", lambda *a, **kw: (drained_on_sigterm.append(True), orig_drain(*a, **kw))[1]
    )
    serve_until_stopped(f2, drain=True)
    assert drained_on_sigterm == [True]
    f2.close()

    f3 = _frontend(router)
    taken = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    try:
        with pytest.raises(OSError, match="in use"):
            serve(f3, "127.0.0.1", taken.server_address[1], False, "test")
    finally:
        taken.server_close()
    assert not f3._thread.is_alive()  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(UnavailableError):
        f3.submit(RouterRequest("target", [1], Sampling(1)))


def test_router_startup_health_and_load_balancing(
    sockets: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    addr = f"ipc://{sockets / 'r_missing'}"
    r = Router(addr, {"target": RoutePlan("missing")})
    w = _worker(sockets, "d0", "decode", addr)
    t = threading.Thread(target=w.serve, daemon=True)
    t.start()
    with pytest.raises(ValueError, match="no workers"):
        r.start(1, timeout=30.0)
    r.shutdown()
    t.join(timeout=10)
    w.transport.close()

    r_fail = Router(f"ipc://{sockets / 'r_fail'}", {})
    with pytest.raises(RuntimeError, match="died"):
        r_fail.start(
            1, timeout=30.0, check=lambda: (_ for _ in ()).throw(RuntimeError("a worker died"))
        )
    r_fail.shutdown()

    addr2 = f"ipc://{sockets / 'r_health'}"
    r2 = Router(addr2, {"target": RoutePlan("decode")})
    w2 = _worker(sockets, "d1", "decode", addr2)
    t2 = threading.Thread(target=w2.serve, daemon=True)
    t2.start()
    dead = threading.Event()

    def check() -> None:
        if dead.is_set():
            raise RuntimeError("a worker died")

    r2.start(1, timeout=30.0, check=check)
    r2.poll()
    dead.set()
    # Advance Router's health-check clock instead of sleeping 1 s.
    now = time.monotonic() + 2.0
    monkeypatch.setattr("kvrelay.cluster.router.time.monotonic", lambda: now)
    with pytest.raises(RuntimeError, match="died"):
        r2.poll()
    r2.shutdown()
    t2.join(timeout=10)
    w2.transport.close()

    r_bal = Router(
        f"ipc://{sockets / 'r_bal'}",
        {
            "split": RoutePlan("decode", Route.TRANSFER, "identity", prefill="prefill"),
            "both": RoutePlan("both", Route.TRANSFER, "identity", prefill="decode"),
            "native": RoutePlan("both"),
        },
    )
    r_bal.pools = {"prefill": ["a", "b"], "decode": ["c", "d"], "both": ["e", "f"]}
    for name in "abcdef":
        r_bal.load[name] = r_bal.tokens[name] = 0
    # Tie rotation per pool.
    picked = [
        r_bal.pick("decode"),
        r_bal.pick("prefill"),
        r_bal.pick("decode"),
        r_bal.pick("prefill"),
    ]
    assert sorted(picked) == ["a", "b", "c", "d"]
    # Prefill pools balance by tokens first; decode/both by requests first.
    for first, second in r_bal.pools.values():
        r_bal.book(first, 1, 1000)
        r_bal.book(second, 2, 10)
        r_bal.book(second, 3, 10)
    assert r_bal.pick("prefill") == "b"
    assert r_bal.pick("decode") == "c"
    assert r_bal.pick("both") == "e"
    for _ in range(2):
        r_bal.release("a", 1)
    assert (r_bal.load["a"], r_bal.tokens["a"]) == (0, 0)
    r_bal.shutdown()


def test_picks_that_exclude_a_worker_take_no_turn(sockets: Path) -> None:
    router = Router(f"ipc://{sockets / 'r_turns'}", {"native": RoutePlan("both")})
    router.pools = {"both": ["a", "b"]}
    router.load = {"a": 0, "b": 0}
    router.tokens = {"a": 0, "b": 0}
    firsts: list[str] = []
    for _ in range(4):
        first = router.pick("both")
        assert router.pick("both", exclude=first) != first
        firsts.append(first)
    assert firsts == ["b", "a", "b", "a"]
    router.close()


def test_router_late_decode_pick_duplicates_reports_and_cycles(sockets: Path) -> None:
    addr = f"ipc://{sockets / 'r_late'}"
    plans = {
        "target": RoutePlan("decode"),
        "transfer": RoutePlan("decode", Route.TRANSFER, "ridge", prefill="prefill", maps=True),
    }
    r = Router(addr, plans)
    workers = _hand_workers(
        sockets, addr, {"prefill-0": "prefill", "decode-0": "decode", "decode-1": "decode"}
    )
    try:
        r.start(3, timeout=30.0)
        transfer = r.generate(RouterRequest("transfer", [1, 2, 3, 4], Sampling(1)))
        assert r.timelines[transfer].workers == ("prefill-0",)
        native = r.generate(RouterRequest("target", [5, 6], Sampling(1)))
        busy = r.timelines[native].workers[0]
        workers["prefill-0"].send(
            addr, ExportReady(transfer, "prefill-0", [TensorSpec("keys", "uint8", [4], 0, 4)])
        )
        for _ in range(100):
            r.poll(0.05)
            if "exported" in r.timelines[transfer].stages:
                break
        [(_, decode)] = [r.timelines[transfer].workers]
        assert decode != busy
        assert r.load == {"prefill-0": 1, "decode-0": 1, "decode-1": 1}
        gen = receive(workers[decode], 2)[-1]
        assert isinstance(gen, Generate)
        assert gen.cache is not None
        assert gen.id == transfer
        workers[decode].send(addr, TransferStage(transfer, "fetched"))
        for _ in range(100):
            r.poll(0.05)
            if "fetched" in r.timelines[transfer].stages:
                break
        assert r.load == {"prefill-0": 0, "decode-0": 1, "decode-1": 1}

        # Finished tokens arriving during report() are preserved for the next poll().
        workers[busy].send(addr, Tokens(native, [2], True))
        for name, box in workers.items():
            box.send(addr, WorkerMetrics(name, {}))
        assert set(r.report(timeout=10.0)) == set(workers)
        assert r.poll() == [native]
        assert r.poll() == []
    finally:
        r.close()
        for box in workers.values():
            box.close()

    dup_addr = f"ipc://{sockets / 'r_dup'}"
    r_dup = Router(dup_addr, {"target": RoutePlan("decode")})
    dup_w = _hand_workers(sockets, dup_addr, {"decode-0": "decode"})
    dup_w["decode-0"].send(
        dup_addr, WorkerHello("decode-0", "decode", "ipc://elsewhere", b"", MemoryRegion(0, 0, 0))
    )
    try:
        with pytest.raises(ValueError, match="two workers"):
            r_dup.start(2, timeout=30.0)
    finally:
        r_dup.close()
        dup_w["decode-0"].close()

    cyc = {
        "one": RoutePlan("x", Route.TRANSFER, "ridge", prefill="y", maps=True),
        "other": RoutePlan("y", Route.TRANSFER, "ridge", prefill="x", maps=True),
        "native": RoutePlan("x"),
    }
    with pytest.raises(ValueError, match="cycle of pools"):
        Router(f"ipc://{sockets / 'r_cyc'}", cyc)
    del cyc["other"]
    Router(f"ipc://{sockets / 'r_cyc2'}", cyc).close()


def test_router_plan_sampling_and_request_validation(sockets: Path) -> None:
    over = 1 << 32
    for kwargs, msg in (
        ({"relay_route": Route.TARGET, "prefill": "prefill"}, "only a transfer prefills"),
        ({"relay_route": Route.TRANSFER, "mapper": None}, "transfer plan"),
        ({"relay_route": Route.TARGET, "mapper": "ridge"}, "transfer plan"),
    ):
        with pytest.raises(ValueError, match=msg):
            RoutePlan("decode", **kwargs)  # type: ignore[arg-type]
    for bad_sampling, msg in (
        (Sampling(over), "max_tokens"),
        (Sampling(1, stop_ids=[over]), "stop token ids"),
        (Sampling(max_tokens=True), "max_tokens"),  # type: ignore[arg-type]
        (Sampling(max_tokens=1, temperature=True), "temperature"),  # type: ignore[arg-type]
        (Sampling(max_tokens=1, stop_ids=[False]), "stop token ids"),  # type: ignore[list-item]
    ):
        with pytest.raises(ValueError, match=msg):
            bad_sampling.params()
    for bad_ids in ([True, 1], [1, False]):
        with pytest.raises(ValueError, match="integers in"):
            check_token_ids(bad_ids, "prompt")

    plans = {
        "target": RoutePlan("decode"),
        "transfer": RoutePlan("decode", Route.TRANSFER, "ridge", prefill="prefill", maps=True),
    }
    r = Router(f"ipc://{sockets / 'r_val'}", plans)
    aligned = TokenAlignment((7, 8, 9), 2, 0, (0, 1))
    bad_prompt = RouterRequest("transfer", [1, 2], Sampling(1))
    object.__setattr__(bad_prompt, "prompt", ["bad"])
    refused = [
        (RouterRequest("missing", [1, 2], Sampling(1)), "no route"),
        (bad_prompt, "prompt"),
        (RouterRequest("target", [1], Sampling(1, -1.0)), "temperature"),
        (RouterRequest("target", [1], Sampling(1, float("inf"))), "temperature"),
        (RouterRequest("target", [1], Sampling(over)), "max_tokens"),
        (RouterRequest("target", [1], Sampling(0)), "at least one token"),
        (RouterRequest("target", [1], Sampling(1, stop_ids=[-1])), "stop token ids"),
        (RouterRequest("target", [], Sampling(1)), "empty"),
        (RouterRequest("target", [over], Sampling(1)), "prompt token ids"),
        (RouterRequest("target", [-1], Sampling(1)), "prompt token ids"),
        (RouterRequest("target", [1, 2, 3], Sampling(1), aligned), "only a transfer"),
        (RouterRequest("transfer", [1, 2], Sampling(1), aligned), "compute one"),
        (
            RouterRequest("transfer", [1, 2], Sampling(1), TokenAlignment((over, 1), 1, 0, (0,))),
            "source token",
        ),
        (
            RouterRequest("transfer", [1, 2, 3], Sampling(1), TokenAlignment((), 0, 0, ())),
            "capture",
        ),
        (
            RouterRequest(
                "transfer", [10, 20, 30], Sampling(1), TokenAlignment((1, 2), 0, 0, (0,))
            ),
            "capture",
        ),
        (
            RouterRequest(
                "transfer", [10, 20, 30], Sampling(1), TokenAlignment((1, 2), 3, 0, (0,))
            ),
            "capture",
        ),
        (
            RouterRequest(
                "transfer", [10, 20, 30], Sampling(1), TokenAlignment((1, 2), 1, -1, (0,))
            ),
            "map at",
        ),
        (
            RouterRequest("transfer", [10, 20, 30], Sampling(1), TokenAlignment((1, 2), 1, 0, ())),
            "map at",
        ),
        (
            RouterRequest("transfer", [10, 20, 30], Sampling(1), TokenAlignment((1, 2), 1, 1, ())),
            "source index",
        ),
        (
            RouterRequest(
                "transfer", [10, 20, 30], Sampling(1), TokenAlignment((1, 2), 1, 0, (2,))
            ),
            "captured",
        ),
    ]
    try:
        for req, msg in refused:
            with pytest.raises(ValueError, match=msg):
                r.check(req)
        r.check(RouterRequest("transfer", [1, 2, 3], Sampling(1), aligned))
    finally:
        r.close()


def test_server_ignores_work_bundled_with_shutdown(sockets: Path) -> None:
    defer_backend = _StubBackend(stop_after=2)
    defer_srv = _worker(
        sockets, "defer", "pool", f"ipc://{sockets / 'r2'}", pool_bytes=4096, backend=defer_backend
    )
    try:
        msg = Generate(1, [1, 2], Sampling(1), Route.TARGET)
        assert defer_srv.step_once([Shutdown(), msg]) is True
        assert defer_backend.generated == 0
        assert defer_srv.step_once([msg]) is False
        assert defer_backend.generated == 0
    finally:
        defer_srv.transport.close()


# Serves its route natively under an id it claims, the way an extension's handler would.
class _NativeHandler:
    def __init__(self) -> None:
        self.requests: dict[int, tuple[int, str, Timeline]] = {}

    def check(self, request: RouterRequest) -> None:
        pass

    def start(self, router: Router, request: RouterRequest, now: float) -> int:
        req_id, sub_id = router.alloc_id(), router.alloc_id()
        worker = router.pick("decode")
        router.claim(sub_id, self)
        router.send(worker, Generate(sub_id, request.prompt, request.sampling, Route.TARGET))
        router.book(worker, sub_id, len(request.prompt))
        timeline = Timeline(request.route, len(request.prompt), now, (worker,))
        router.register_request(req_id, timeline)
        self.requests[sub_id] = (req_id, worker, timeline)
        return req_id

    def handle(
        self,
        router: Router,
        message: ExportReady | TransferStage | Tokens | RequestRejected,
        now: float,
    ) -> int | None:
        assert isinstance(message, Tokens)
        req_id, worker, timeline = self.requests[message.id]
        timeline.tokens += message.tokens
        timeline.token_times += [now] * len(message.tokens)
        if not message.done:
            return None
        timeline.done = now
        timeline.extra["handled"] = 1.0
        router.release(worker, message.id)
        router.disown(message.id)
        router.complete_request(req_id)
        return req_id


def test_route_handlers_take_over_their_routes(sockets: Path) -> None:
    address = f"ipc://{sockets / 'r_handler'}"
    router = Router(address, {"handled": RoutePlan("decode", handler=_NativeHandler())})
    worker = _worker(sockets, "decode-0", "decode", address)
    thread = threading.Thread(target=worker.serve, daemon=True)
    thread.start()
    try:
        router.start(1, timeout=30.0)
        req_id = router.generate(RouterRequest("handled", [5, 6, 7], Sampling(3)))
        finished: list[int] = []
        for _ in range(1000):
            finished += router.poll(0.05)
            if finished:
                break
        assert finished == [req_id]
        timeline = router.timelines[req_id]
        assert (timeline.tokens, timeline.extra) == ([7, 8, 9], {"handled": 1.0})
        assert router.load == {"decode-0": 0}
        assert router.in_flight == 0
        assert not router._owners  # pyright: ignore[reportPrivateUsage]
    finally:
        router.shutdown()
        thread.join(timeout=10)
        worker.transport.close()


def test_dense_backend_scores_prompts() -> None:
    prompt = list(range(1, 25))
    runner = FakeRunner(2, pages=32, chunk_tokens=64, context_length=256)
    with Relay(None, runner) as relay:
        backend = DenseBackend(relay)
        for sampling, score_from, message in (
            (Sampling(0), None, "at least one token or score"),
            (Sampling(1), 0, "score_from"),
            (Sampling(1), len(prompt), "score_from"),
        ):
            request = Generate(9, prompt, sampling, Route.TARGET, score_from=score_from)
            with pytest.raises(ValueError, match=message):
                backend.generate(request, None)
        backend.generate(Generate(1, prompt, Sampling(0), Route.TARGET, score_from=20), None)
        backend.generate(Generate(2, prompt, Sampling(1), Route.TARGET, score_from=20), None)
        backend.generate(Generate(3, prompt, Sampling(2), Route.TARGET), None)
        finished: dict[int, Tokens] = {}
        tokens: dict[int, list[int]] = {}
        for _ in range(100):
            for message in backend.step().tokens:
                tokens.setdefault(message.id, []).extend(message.tokens)
                if message.done:
                    finished[message.id] = message
            if len(finished) == 3:
                break
    assert {id: len(new) for id, new in tokens.items()} == {1: 0, 2: 1, 3: 2}
    for id in (1, 2):
        scores = finished[id].prompt_scores
        assert scores is not None
        assert len(scores) == len(prompt) - 20
        assert all(len(score.top_logprobs) == 1 for score in scores)
    assert finished[3].prompt_scores is None
