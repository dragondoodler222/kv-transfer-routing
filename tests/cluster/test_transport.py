from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from cluster.movers import LocalTransport
from kvrelay.cluster.messages import TensorSpec
from kvrelay.cluster.pool import layout_bytes
from kvrelay.cluster.settings import WorkerConfig
from kvrelay.cluster.transport import WorkerTransport


def _transport(sockets: Path, name: str, pool_bytes: int) -> WorkerTransport:
    address = f"ipc://{sockets / name}"
    worker = WorkerConfig(name, "pool", "", address, address, pool_bytes)
    return WorkerTransport(worker, torch.device("cpu"), transport=LocalTransport)


@pytest.fixture
def transports(sockets: Path) -> Iterator[tuple[WorkerTransport, WorkerTransport]]:
    prefill, decode = _transport(sockets, "prefill", 4096), _transport(sockets, "decode", 4096)
    peers = [prefill.hello(), decode.hello()]
    prefill.connect(peers)
    decode.connect(peers)
    try:
        yield prefill, decode
    finally:
        prefill.close()
        decode.close()


def test_exports_and_fetches_caches(transports: tuple[WorkerTransport, WorkerTransport]) -> None:
    prefill, decode = transports
    assert prefill.hello().region.memory == "DRAM"
    assert decode.hello().region.memory == "DRAM"
    keys = torch.randn(2, 5, 1, 8).bfloat16()
    entries = torch.randint(0, 256, (3, 288), dtype=torch.uint8)
    assert prefill.reserve_export(7, layout_bytes([keys.numel() * 2, entries.numel()]))
    assert not prefill.reserve_export(8, 4096)
    with pytest.raises(ValueError, match="can't fit"):
        prefill.reserve_export(9, 4097)
    prefill.stage_export(7, {"keys": keys, "entries": entries})
    [(id, specs)] = prefill.poll_staged_exports()
    assert id == 7
    assert decode.start_fetch(7, "prefill", specs)
    [(id, tensors, transfer)] = decode.poll_fetches()
    assert id == 7
    assert torch.equal(tensors["keys"], keys)
    assert torch.equal(tensors["entries"], entries)
    assert transfer.peer == "prefill"
    assert transfer.nbytes >= keys.numel() * 2 + entries.numel()
    assert prefill.reclaim_pool() == [7]
    assert prefill.reserve_export(8, 4096)
    with pytest.raises(RuntimeError, match="outgrew"):
        prefill.stage_export(8, {"big": torch.zeros(4097, dtype=torch.uint8)})
    assert not decode.busy
    assert tensors["keys"].data_ptr() >= decode.pool.data_ptr()
    assert decode._ranges.used > 0  # pyright: ignore[reportPrivateUsage]
    decode.release_fetched(7)
    decode.reclaim_pool()
    assert decode._ranges.used == 0  # pyright: ignore[reportPrivateUsage]


def test_refuses_what_fits_only_before_alignment(sockets: Path) -> None:
    exporter = _transport(sockets, "exporter", 300)
    try:
        with pytest.raises(ValueError, match="can't fit"):
            exporter.reserve_export(1, 290)
    finally:
        exporter.close()


def test_endpoints_keep_their_ranges_on_errors(
    transports: tuple[WorkerTransport, WorkerTransport],
) -> None:
    prefill, decode = transports
    assert prefill.reserve_export(1, 256)
    with pytest.raises(ValueError, match="non-empty"):
        prefill.reserve_export(2, 0)
    with pytest.raises(RuntimeError, match="already has room"):
        prefill.reserve_export(1, 256)
    prefill.stage_export(1, {"keys": torch.ones(64, dtype=torch.uint8)})
    [(_, specs)] = prefill.poll_staged_exports()
    prefill._transport.notifications = lambda: [b"1", b"1", b"999"]  # type: ignore[method-assign]  # pyright: ignore[reportPrivateUsage]
    assert prefill.reclaim_pool() == [1]
    assert prefill._ranges.used == 0  # pyright: ignore[reportPrivateUsage]
    assert prefill.reserve_export(1, 256)
    prefill.stage_export(1, {"keys": torch.ones(64, dtype=torch.uint8)})
    [(_, specs)] = prefill.poll_staged_exports()
    with pytest.raises(ValueError, match="no tensors"):
        decode.start_fetch(1, "prefill", [])

    def fail(*_: object) -> object:
        raise RuntimeError("the network is down")

    read = decode._transport.read  # pyright: ignore[reportPrivateUsage]
    decode._transport.read = fail  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]
    with pytest.raises(RuntimeError, match="network"):
        decode.start_fetch(1, "prefill", specs)
    assert decode._ranges.used == 0  # pyright: ignore[reportPrivateUsage]
    decode._transport.read = read  # pyright: ignore[reportPrivateUsage]
    assert decode.start_fetch(1, "prefill", specs)
    with pytest.raises(RuntimeError, match="already reading"):
        decode.start_fetch(1, "prefill", specs)


def test_fetch_bounds_and_no_double_release_on_fetched_error(sockets: Path) -> None:
    prefill, decode = _transport(sockets, "prefill", 4096), _transport(sockets, "decode", 4096)
    released: list[object] = []
    try:
        peers = [prefill.hello(), decode.hello()]
        prefill.connect(peers)
        decode.connect(peers)
        bad = [TensorSpec("keys", "uint8", [64], 4080, 64)]
        with pytest.raises(ValueError, match="outside"):
            decode.start_fetch(10, "prefill", bad)
        assert decode._ranges.used == 0  # pyright: ignore[reportPrivateUsage]

        original_read = decode._transport.read  # pyright: ignore[reportPrivateUsage]
        handles: list[object] = []

        def tracked_read(*args: object) -> object:
            original_read(*args)  # pyright: ignore[reportArgumentType]
            token = object()
            handles.append(token)
            return token

        decode._transport.read = tracked_read  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]
        for req_id in (1, 2, 3):
            assert prefill.reserve_export(req_id, 256)
            prefill.stage_export(req_id, {"keys": torch.full((64,), req_id, dtype=torch.uint8)})
        exported = prefill.poll_staged_exports()
        assert len(exported) == 3
        for req_id, specs in exported:
            assert decode.start_fetch(req_id, "prefill", specs)

        calls = 0
        original_done = decode._transport.done  # pyright: ignore[reportPrivateUsage]
        original_finish = decode._transport.finish  # pyright: ignore[reportPrivateUsage]

        def failing_done(handle: object) -> bool:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("transport check failed")
            return original_done(handle)

        def tracking_finish(handle: object) -> float | None:
            released.append(handle)
            return original_finish(handle)

        decode._transport.done = failing_done  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]
        decode._transport.finish = tracking_finish  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]
        with pytest.raises(RuntimeError, match="transport check failed"):
            decode.poll_fetches()
    finally:
        for transport in (prefill, decode):
            transport.close()
    # Handle 0 finished in poll_fetches(), handle 1 failed in done(), handle 2 finished in close().
    assert released == [handles[0], handles[2]]


@pytest.mark.gpu
def test_nixl_reads_dram_exporter_into_vram_reader(sockets: Path) -> None:
    exporter = WorkerTransport(
        WorkerConfig("dram", "source", "", f"ipc://{sockets / 'dram'}", "", 1024 * 1024),
        torch.device("cpu"),
    )
    reader = WorkerTransport(
        WorkerConfig("vram", "target", "", f"ipc://{sockets / 'vram'}", "", 1024 * 1024),
        torch.device("cuda:0"),
    )
    try:
        peers = [exporter.hello(), reader.hello()]
        assert peers[0].region.memory == "DRAM"
        assert peers[1].region.memory == "VRAM"
        exporter.connect(peers)
        reader.connect(peers)
        payload = torch.randint(0, 256, (64, 288), dtype=torch.uint8)
        assert exporter.reserve_export(1, layout_bytes([payload.numel()]))
        exporter.stage_export(1, {"20": payload})
        [(req_id, specs)] = exporter.poll_staged_exports()
        assert req_id == 1
        assert reader.start_fetch(1, "dram", specs)
        fetched = reader.poll_fetches()
        while not fetched:
            fetched = reader.poll_fetches()
        _, tensors, _ = fetched[0]
        assert tensors["20"].is_cuda
        assert torch.equal(tensors["20"].cpu(), payload)
        reader.release_fetched(1)
    finally:
        reader.close()
        exporter.close()
