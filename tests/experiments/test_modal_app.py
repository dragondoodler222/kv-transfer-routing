import subprocess
import threading
import time
from collections.abc import Callable

import modal
import pytest

import modal_app


def test_commits_every_volume_despite_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    committed: list[str] = []

    def commit(volume: modal.Volume) -> None:
        name = names[id(volume)]
        if name == "broken":
            raise RuntimeError("commit failed")
        committed.append(name)

    volumes: modal_app.Volumes = {
        "/a": modal.Volume.from_name("a"),
        "/broken": modal.Volume.from_name("broken"),
        "/b": modal.Volume.from_name("b"),
    }
    names = {id(volume): str(path).strip("/") for path, volume in volumes.items()}
    monkeypatch.setattr(modal.Volume, "commit", commit)
    with pytest.raises(RuntimeError, match="commit failed"):
        modal_app.commit_volumes(volumes)
    assert committed == ["a", "b"]
    committed.clear()
    modal_app.commit_volumes({"/a": volumes["/a"], "/b": volumes["/b"]})
    assert committed == ["a", "b"]


def _eventually(condition: Callable[[], bool]) -> bool:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return condition()


def test_periodic_commits_stop_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def commit(volume: modal.Volume) -> None:
        calls.append(len(calls))
        if len(calls) == 1:
            raise RuntimeError("commit failed")

    monkeypatch.setattr(modal.Volume, "commit", commit)
    stop = modal_app.commit_periodically({"/r": modal.Volume.from_name("r")}, 0.001)
    assert _eventually(lambda: len(calls) >= 3)
    stop()
    stopped_at = len(calls)
    time.sleep(0.05)
    assert len(calls) == stopped_at


def test_execute_commits_results_periodically_then_everything(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, str]] = []
    names: dict[int, str] = {}
    main = threading.current_thread().name

    def commit(volume: modal.Volume) -> None:
        events.append((names[id(volume)], threading.current_thread().name))

    def run(*_: object, **__: object) -> subprocess.CompletedProcess[str]:
        assert _eventually(lambda: len(events) >= 3)
        return subprocess.CompletedProcess([], 3)

    volumes: modal_app.Volumes = {
        modal_app.RESULTS: modal.Volume.from_name("results"),
        modal_app.ARTIFACTS: modal.Volume.from_name("artifacts"),
        "/cache": modal.Volume.from_name("cache"),
    }
    for path, volume in volumes.items():
        if path == modal_app.RESULTS:
            names[id(volume)] = "results"
        elif path == modal_app.ARTIFACTS:
            names[id(volume)] = "artifacts"
        else:
            names[id(volume)] = "cache"
    monkeypatch.setattr(modal.Volume, "commit", commit)
    monkeypatch.setattr(modal_app, "PERIODIC_COMMIT_SECONDS", 0.001)
    monkeypatch.setattr(modal_app, "compile_caches", dict)
    monkeypatch.setattr(modal_app.subprocess, "run", run)
    monkeypatch.setenv("PATH", "/usr/bin")
    finished: list[int] = []
    status = modal_app.execute(
        "true", "abc", volumes, finished=lambda: finished.append(len(events))
    )
    assert status == 3
    first_final = events.index(("results", main))
    assert first_final >= 3
    for name, thread in events[:first_final]:
        assert name in ("results", "artifacts")
        assert thread != main
    assert events[first_final:] == [("results", main), ("artifacts", main), ("cache", main)]
    assert finished == [first_final]


def testfanout_cmds_expands_tasks_and_respects_handoff() -> None:
    from experiments.tasks import QUESTION_STARTS, TASKS

    base = "python -m experiments p m benchmark"
    assert modal_app.fanout_cmds(base, "all") == [f"{base} --tasks {t.task}" for t in TASKS]
    handoff = f"{base} --question-handoff"
    assert modal_app.fanout_cmds(handoff, "all") == [
        f"{handoff} --tasks {t.task}" for t in TASKS if t.task in QUESTION_STARTS
    ]
    assert modal_app.fanout_cmds(base, "mmlu, gsm8k_cot") == [
        f"{base} --tasks mmlu",
        f"{base} --tasks gsm8k_cot",
    ]
    with pytest.raises(SystemExit, match="pass TASKS"):
        modal_app.fanout_cmds(f"{base} --tasks mmlu", "all")


def test_node_respects_selected_routes() -> None:
    assert modal_app.node("disaggregated-4-4-b300") == {
        "gpu": "B300:8",
        "cpu": 64,
        "memory": 512 * 1024,
    }
    launch = "python -m experiments p m bench-serve --cluster disaggregated-4-4-b300 --rate 1"
    target_only = f"{launch} --routes target"
    assert modal_app.node_for_cmd("disaggregated-4-4-b300", target_only) == {
        "gpu": "B300:4",
        "cpu": 32,
        "memory": 256 * 1024,
    }
    mix_target = f"{launch} --mix target=1"
    assert modal_app.node_for_cmd("disaggregated-4-4-b300", mix_target)["gpu"] == "B300:4"


def test_benchmark_has_work_runs_without_cuda_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    import experiments.benchmark as benchmark_mod

    def no_cuda() -> str:
        raise RuntimeError("Found no NVIDIA driver on your system")

    monkeypatch.setattr(torch.cuda, "get_device_name", no_cuda)
    seen: list[bool] = []

    def fake_pending(
        context: object, args: object, *, device: bool = True
    ) -> tuple[dict[object, object], dict[str, set[object]]]:
        seen.append(device)
        return {}, {"mmlu": set()}

    monkeypatch.setattr(benchmark_mod, "pending_tasks", fake_pending)
    base = "python -m experiments qwen3-1.7b-32b none benchmark --tasks mmlu"
    assert modal_app._benchmark_has_work(base) is False  # pyright: ignore[reportPrivateUsage]
    assert seen == [False]
    assert modal_app._benchmark_has_work(f"{base} --replace") is True  # pyright: ignore[reportPrivateUsage]
    assert seen == [False]
