import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import msgspec
import pytest

from experiments.serving import cluster
from experiments.serving.cluster import ProcessGroup, RunningCluster, kill, spawn_with_settings
from kvrelay.cluster.router import Router

STUBBORN = """
import signal, subprocess, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
print(child.pid, flush=True)
time.sleep(60)
"""
QUICK = "import time; time.sleep(0.2)"


def _spawn(code: str) -> subprocess.Popen[bytes]:
    command = [sys.executable, "-c", code]
    return subprocess.Popen(command, stdout=subprocess.PIPE, process_group=0)


# Unparented killed children remain zombies until init reaps them.
# If init reaps the process between open() and read(), /proc raises ProcessLookupError.
def _gone(pid: int) -> bool:
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return True
    return "State:\tZ" in status


def _running(sockets: Path, processes: list[subprocess.Popen[bytes]]) -> RunningCluster:
    running = RunningCluster.__new__(RunningCluster)
    running.router = Router(f"ipc://{sockets / 'router'}", {})
    group = ProcessGroup()
    group.processes.extend(processes)
    group.on_close(running.router.close)
    running._group = group  # pyright: ignore[reportPrivateUsage]
    running._workers = len(processes)  # pyright: ignore[reportPrivateUsage]
    running._serving = True  # pyright: ignore[reportPrivateUsage]
    return running


def test_kill_stops_whole_process_groups() -> None:
    worker = _spawn(STUBBORN)
    assert worker.stdout is not None
    child = int(worker.stdout.readline())
    kill([worker])
    assert worker.returncode == -signal.SIGKILL
    deadline = time.monotonic() + 10
    while not _gone(child) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert _gone(child)


def test_running_gives_idle_workers_a_grace_period(
    sockets: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cluster, "GRACE_SECONDS", 1.0)
    quick, stubborn = _spawn(QUICK), _spawn(STUBBORN)
    started = time.monotonic()
    _running(sockets, [quick, stubborn]).__exit__()
    assert quick.returncode == 0
    assert stubborn.returncode == -signal.SIGKILL
    assert time.monotonic() - started < 5


def test_running_kills_workers_at_once_on_an_error(
    sockets: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cluster, "GRACE_SECONDS", 60.0)
    stubborn = _spawn(STUBBORN)
    started = time.monotonic()
    error = KeyboardInterrupt()
    _running(sockets, [stubborn]).__exit__(KeyboardInterrupt, error, None)
    assert stubborn.returncode == -signal.SIGKILL
    assert time.monotonic() - started < 5


def test_kill_goes_on_past_groups_it_may_not_signal(monkeypatch: pytest.MonkeyPatch) -> None:
    first, second = _spawn(STUBBORN), _spawn(STUBBORN)
    killpg = os.killpg

    def refuse_first(pgid: int, number: int) -> None:
        if pgid == first.pid:
            raise PermissionError("not ours")
        killpg(pgid, number)

    monkeypatch.setattr(os, "killpg", refuse_first)
    monkeypatch.setattr(cluster, "REAP_SECONDS", 1.0)
    try:
        kill([first, second])
        assert second.returncode == -signal.SIGKILL
    finally:
        killpg(first.pid, signal.SIGKILL)
        first.wait()


READ_KEYS = """
import json
import sys
from pathlib import Path
settings = json.loads(Path(sys.argv[1]).read_text())
expected = [f"mmlu_high_school_biology.{i}" for i in range(100000)]
sys.exit(0 if settings["keys"] == expected else 3)
"""


class _LongSettings(msgspec.Struct):
    keys: list[str]


def test_workers_get_settings_too_long_for_argv() -> None:
    settings = _LongSettings([f"mmlu_high_school_biology.{i}" for i in range(100000)])
    assert len(msgspec.json.encode(settings)) > 20 * 128 * 1024
    worker = spawn_with_settings([sys.executable, "-c", READ_KEYS], settings, os.environ)
    assert worker.wait(timeout=60) == 0
