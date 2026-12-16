import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

from cluster.movers import LocalTransport
from kvrelay.cluster.dense import DenseBackend
from kvrelay.cluster.messages import Mailbox, Message
from kvrelay.cluster.router import RoutePlan, Router
from kvrelay.cluster.server import WorkerServer
from kvrelay.cluster.settings import WorkerConfig
from kvrelay.cluster.transport import WorkerTransport

TOKEN_BYTES = 16


def local_worker(
    sockets: Path, name: str, pool: str, router: str, backend: Any, pool_bytes: int = 1 << 16
) -> WorkerServer:
    address = f"ipc://{sockets / name}"
    cfg = WorkerConfig(name, pool, router, address, address, pool_bytes)
    transport = WorkerTransport(cfg, torch.device("cpu"), transport=LocalTransport)
    return WorkerServer(transport, backend)


def receive(mailbox: Mailbox, count: int) -> list[Message]:
    messages: list[Message] = []
    while len(messages) < count:
        batch = mailbox.receive(timeout=5.0)
        assert batch, f"{len(messages)} of {count} messages came"
        messages += batch
    return messages


@contextmanager
def local_cluster(
    sockets: Path,
    plans: dict[str, RoutePlan],
    worker_relays: Sequence[tuple[str, str, Any]],
) -> Generator[tuple[Router, list[WorkerServer]]]:
    router_addr = f"ipc://{sockets / 'router'}"
    router = Router(router_addr, plans)
    workers = [
        local_worker(
            sockets,
            name,
            pool,
            router_addr,
            DenseBackend(relay, export_kv_bytes_per_token=2 * TOKEN_BYTES),
        )
        for name, pool, relay in worker_relays
    ]
    for worker in workers:
        worker.transport.tell_router(worker.transport.hello())
    router.start(len(workers))
    for worker in workers:
        assert worker._wait_for_peers()[0]  # pyright: ignore[reportPrivateUsage]
    try:
        yield router, workers
    finally:
        router.close()
        for worker in workers:
            worker.transport.close()


# Steps workers and router deterministically, then drains cancellations and transports until idle.
def drive_cluster(router: Router, workers: Sequence[WorkerServer], *, steps: int = 80) -> list[int]:
    done: list[int] = []
    for _ in range(steps):
        for w in workers:
            w.step_once(w.transport.receive())
        done.extend(router.poll(0.002))
        if done and router.in_flight == 0:
            break
    deadline = time.monotonic() + 2.0
    idle_passes = 0
    while idle_passes < 2 and time.monotonic() < deadline:
        progressed = False
        for w in workers:
            messages = w.transport.receive(timeout=0.005)
            if messages or w.backend.busy or w.transport.busy:
                progressed = True
            w.step_once(messages)
        if router.poll(0.002):
            progressed = True
        idle_passes = 0 if progressed else idle_passes + 1
    return done
