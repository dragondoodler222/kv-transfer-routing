import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import pytest

from experiments.baselines.vllm.plot import (
    VLLMWorkloadsFigure,
    VLLMWorkloadSpec,
    vllm_figure_available,
)
from experiments.plots.__main__ import PAPER_TABLE, all_figure_names
from experiments.plots.__main__ import main as plots_main
from experiments.plots.benchmarks import (
    TASK_LABELS,
    TASK_LAYOUT,
    BenchArm,
    BenchmarkFigure,
    collect_task_bars,
    load_task,
    mean_and_ci95,
    paired_score_ratio,
)
from experiments.plots.figures import (
    BENCHMARK_FIGURES,
    CONCURRENCY_FIGURES,
    HANDOFF_FIGURES,
    SERVING_FIGURES,
    VLLM_WORKLOAD_FIGURES,
)
from experiments.plots.handoff import (
    HandoffFigure,
    collect_handoff_stats,
    extract_handoff_sizes,
    load_handoff_task,
    summarize_quantiles,
)
from experiments.plots.serving import (
    ServeArm,
    compute_colocated_stages,
    compute_stages,
    effective_gpus,
    load_serve_run,
)
from experiments.plots.style import warn_mixed_commits
from experiments.tasks import TASKS, hands_off
from kvrelay.evaluation.records import Record, ResultDir, RouteInfo, TaskRun


def _write_parquet(
    directory: Path,
    task: str,
    scores: list[float],
    *,
    commit: str = "d63b0b4e0000",
    schema_version: str | None = None,
    native_from: str | None = None,
    prompt_tokens: list[int] | None = None,
    transferred_tokens: list[list[int]] | None = None,
) -> Path:
    records = [
        Record(
            subtask="s",
            question=i,
            question_id=f"q{i}",
            prompt_tokens=16 if prompt_tokens is None else prompt_tokens[i],
            prompt_token_hashes=["h"],
            source_token_hashes=["h"],
            transferred_tokens=[1] if transferred_tokens is None else transferred_tokens[i],
            score=float(score),
            answer=None,
            choice_logprobs=None,
            response=None,
            generation=None,
        )
        for i, score in enumerate(scores)
    ]
    out = ResultDir(directory, {"gpu": "B200"}, RouteInfo("native", "src", "tgt"))
    out.save(task, TaskRun(json.dumps({"native_from": native_from}), commit, 1.0, 0), records)
    path = directory / f"{task}.parquet"
    if schema_version is not None:
        table = pq.read_table(path)
        meta = dict(table.schema.metadata or {}) | {b"schema_version": schema_version.encode()}
        pq.write_table(table.replace_schema_metadata(meta), path)
    return path


def _serve_payload(
    route: str,
    *,
    commit: str = "7b7bb74e0000",
    gpus: int = 4,
    decode_gpus: int = 4,
    tok_s: float = 4000.0,
) -> dict[str, Any]:
    route_summary: dict[str, object] = {
        "requests": 2,
        "rejected": 0,
        "wall_seconds": 1.0,
        "gpus": gpus,
        "ttft": {"mean": 0.2, "p50": 0.2, "p90": 0.25, "p99": 0.3},
        "tpot": {"mean": 0.01, "p50": 0.01, "p90": 0.015, "p99": 0.02},
        "e2e": {"mean": 1.0, "p50": 1.0, "p90": 1.2, "p99": 1.5},
        "output_tokens_per_second": tok_s,
        "output_tokens_per_second_per_gpu": tok_s / gpus,
        "goodput_requests_per_second": 40.0,
    }
    requests: list[dict[str, object]] = [
        {
            "route": route,
            "prompt_tokens": 1000,
            "sent": 10.0,
            "stages": {},
            "transfer": None,
            "token_times": [10.20, 10.21],
            "done": 11.0,
            "error": None,
        }
    ]
    if route == "transfer":
        route_summary["prefill_exported"] = {"mean": 0.01, "p50": 0.01, "p90": 0.01, "p99": 0.01}
        requests[0]["stages"] = {"exported": 10.01, "fetched": 10.04, "mapped": 10.19}
        requests[0]["transfer"] = {"seconds": 0.002, "nbytes": 685_000}
    return {
        "commit": commit,
        "cluster": {
            "name": "test-cluster",
            "pools": {"source": {"gpus": 4}, "target": {"gpus": decode_gpus}},
            "routes": {route: {"decode": "target"}},
        },
        "summary": {"routes": {route: route_summary}, "network": {}},
        "requests": requests,
    }


def _colocated_workers(src_s: float, tgt_s: float) -> dict[str, Any]:
    return {
        "workers": {
            "both-0": {
                "metrics": {
                    "source": {
                        "requests": {
                            "completed_requests": 10,
                            "time_to_first_token_seconds": {"sum": src_s},
                        }
                    },
                    "target": {
                        "requests": {
                            "completed_requests": 10,
                            "time_to_first_token_seconds": {"sum": tgt_s},
                        }
                    },
                }
            }
        }
    }


def test_stats_manifest_and_commit_warnings(capsys: pytest.CaptureFixture[str]) -> None:
    mean, lo, hi = mean_and_ci95(np.array([0.0, 1.0] * 50))
    assert mean == pytest.approx(0.5)
    assert lo == pytest.approx(hi, abs=1e-9)
    assert 0.05 < lo < 0.12
    c_mean, c_lo, c_hi = mean_and_ci95(np.array([0.2, 0.4, 0.6, 0.8]))
    assert c_mean == pytest.approx(0.5)
    assert c_lo > 0.0
    assert c_hi > 0.0

    target = pl.DataFrame(
        {"subtask": ["a", "b"], "question": [0, 1], "question_id": ["x", "y"], "score": [1.0, 1.0]}
    )
    transfer = pl.DataFrame(
        {"subtask": ["b", "a"], "question": [1, 0], "question_id": ["y", "x"], "score": [0.0, 1.0]}
    )
    assert paired_score_ratio(transfer, target) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="different questions"):
        paired_score_ratio(transfer.with_columns(pl.lit("wrong").alias("question_id")), target)
    with pytest.raises(ValueError, match="unpaired"):
        paired_score_ratio(transfer.head(1), target)

    warn_mixed_commits("fig", ["7b7bb74e8034", "7b7bb74e8034"])
    assert capsys.readouterr().out == ""
    warn_mixed_commits("fig", ["7b7bb74e8034", "8f7caf2c0000"])
    out = capsys.readouterr().out
    assert "7b7bb74e" in out
    assert "8f7caf2c" in out
    warn_mixed_commits("fig", ["7b7bb74e8034", "7b7bb74e8034-dirty"])
    assert "7b7bb74e-dirty" in capsys.readouterr().out

    assert [(t.key, t.handoff, t.generative) for t in TASK_LAYOUT] == [
        (t.task, hands_off(t.task), t.metric.generative) for t in TASKS if t.task in TASK_LABELS
    ]
    names = [
        *(f.name for f in BENCHMARK_FIGURES),
        *(f.name for f in HANDOFF_FIGURES),
        *(f.name for f in SERVING_FIGURES),
        *(f.name for f in CONCURRENCY_FIGURES),
        *(f.name for f in VLLM_WORKLOAD_FIGURES),
        *PAPER_TABLE,
    ]
    assert names == all_figure_names()
    assert len(names) == len(set(names))


def test_serving_gpus_stages_and_validation(tmp_path: Path) -> None:
    live_path = tmp_path / "live.json"
    live_payload = _serve_payload("transfer", gpus=8, decode_gpus=4, tok_s=4000.0)
    live_path.write_text(json.dumps(live_payload))

    assert effective_gpus(live_payload, "transfer") == 8
    live_m = load_serve_run(live_path, ServeArm.TRANSFER_LIVE)
    assert (live_m.effective_gpus, live_m.tok_s_per_gpu, live_m.in_ktok_s_per_gpu) == (
        8,
        pytest.approx(500.0),
        pytest.approx(0.125),
    )

    stages = compute_stages(live_payload["requests"])
    assert stages is not None
    assert stages.transfer_ms == pytest.approx(2.0)
    assert (
        stages.export_ms
        + stages.queue_ms
        + stages.transfer_ms
        + stages.map_ms
        + stages.first_token_ms
    ) == pytest.approx(stages.ttft_mean_ms, rel=1e-6)

    coloc = compute_colocated_stages(_colocated_workers(0.4, 0.5), ttft_mean_ms=110.0)
    assert coloc is not None
    assert coloc.colocated
    assert (coloc.export_ms, coloc.map_ms, coloc.queue_ms) == (
        pytest.approx(40.0),
        pytest.approx(50.0),
        pytest.approx(20.0),
    )
    scaled = compute_colocated_stages(_colocated_workers(0.4, 0.6), ttft_mean_ms=80.0)
    assert scaled is not None
    assert (scaled.export_ms, scaled.map_ms, scaled.queue_ms) == (
        pytest.approx(32.0),
        pytest.approx(48.0),
        0.0,
    )

    replay_path = tmp_path / "replay.json"
    replay_path.write_text(json.dumps(live_payload | {"workload": {"replay": True}}))
    with pytest.raises(ValueError, match="replay run"):
        load_serve_run(replay_path, ServeArm.TRANSFER_LIVE)
    for bad_commit in ("", None):
        payload = _serve_payload("target") | {"commit": bad_commit}
        p = tmp_path / "no_commit.json"
        p.write_text(json.dumps(payload))
        with pytest.raises(ValueError, match="missing commit"):
            load_serve_run(p, ServeArm.TARGET)
    multi = _serve_payload("target")
    multi["summary"]["routes"]["source"] = multi["summary"]["routes"]["target"]
    multi_path = tmp_path / "multi.json"
    multi_path.write_text(json.dumps(multi))
    with pytest.raises(ValueError, match="expected 1"):
        load_serve_run(multi_path, ServeArm.TARGET)

    results = tmp_path / "results"
    serve_dir = results / "bench-serve/pair"
    vllm_dir = results / "bench-serve-vllm/pair"
    serve_dir.mkdir(parents=True)
    vllm_dir.mkdir(parents=True)
    vspec = VLLMWorkloadsFigure(
        name="synthetic_vllm",
        title="Model: Resin vs vLLM",
        directory="pair",
        resin_label="Resin (DP=4)",
        vllm_label="vLLM (DP=4)",
        workloads=(VLLMWorkloadSpec(label="1k / 128", filename="run.json"),),
    )
    assert not vllm_figure_available(vspec, results)
    (serve_dir / "run.json").write_text(json.dumps(_serve_payload("target", tok_s=4200.0)))
    (vllm_dir / "run.json").write_text(json.dumps(_serve_payload("target", tok_s=4000.0)))
    assert vllm_figure_available(vspec, results)


def test_benchmark_loader(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(ValueError, match="schema"):
        load_task(_write_parquet(tmp_path, "old", [1.0, 0.0], schema_version="5"))
    with pytest.raises(ValueError, match="missing commit"):
        load_task(_write_parquet(tmp_path, "nc", [1.0, 0.0], commit=""))

    results = tmp_path / "results"
    for task in TASK_LAYOUT:
        _write_parquet(results / "benchmarks/src", task.key, [0.0, 1.0])
        _write_parquet(results / "benchmarks/tgt", task.key, [1.0, 1.0])
        _write_parquet(results / "benchmarks/xfer", task.key, [1.0, 0.0])
        if task.handoff:
            _write_parquet(results / "benchmarks/qh", task.key, [1.0, 1.0], native_from="Q:")

    spec = BenchmarkFigure(
        name="synthetic_bench",
        title="Src → Tgt",
        source_label="Source",
        target_label="Target",
        source_dir="src",
        target_dir="tgt",
        transfer_dir="xfer",
        handoff_dir="qh",
    )
    assert [b.arm for b in dict(collect_task_bars(spec, results))[TASK_LAYOUT[-1]]] == [
        BenchArm.SOURCE,
        BenchArm.TRANSFER,
        BenchArm.HANDOFF,
        BenchArm.TARGET,
    ]
    assert capsys.readouterr().out == ""

    _write_parquet(results / "benchmarks/xfer", "coqa_local", [1.0, 0.0], native_from="Q:")
    assert [b.arm for b in dict(collect_task_bars(spec, results))[TASK_LAYOUT[-1]]] == [
        BenchArm.SOURCE,
        BenchArm.HANDOFF,
        BenchArm.TARGET,
    ]
    assert "not full-prompt transfer" in capsys.readouterr().out

    (results / "benchmarks/xfer/coqa_local.parquet").unlink()
    assert [b.arm for b in dict(collect_task_bars(spec, results))[TASK_LAYOUT[-1]]] == [
        BenchArm.SOURCE,
        BenchArm.HANDOFF,
        BenchArm.TARGET,
    ]
    assert "missing transfer parquet" in capsys.readouterr().out

    _write_parquet(results / "benchmarks/xfer", "coqa_local", [1.0, 0.0])
    _write_parquet(results / "benchmarks/qh", "coqa_local", [1.0, 1.0], native_from=None)
    assert [b.arm for b in dict(collect_task_bars(spec, results))[TASK_LAYOUT[-1]]] == [
        BenchArm.SOURCE,
        BenchArm.TRANSFER,
        BenchArm.TARGET,
    ]
    assert "not Q-handoff" in capsys.readouterr().out

    (results / "benchmarks/qh/coqa_local.parquet").unlink()
    assert [b.arm for b in dict(collect_task_bars(spec, results))[TASK_LAYOUT[-1]]] == [
        BenchArm.SOURCE,
        BenchArm.TRANSFER,
        BenchArm.TARGET,
    ]
    assert "missing handoff parquet" in capsys.readouterr().out


def test_handoff_extraction_and_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = pl.DataFrame(
        {"prompt_tokens": [100, 200, 50], "transferred_tokens": [[80] * 4, [190], [0]]}
    )
    share_pct, recomputed = extract_handoff_sizes(frame)
    np.testing.assert_allclose(recomputed, [20.0, 10.0, 50.0])
    np.testing.assert_allclose(share_pct, [20.0, 5.0, 100.0])
    q = summarize_quantiles(share_pct)
    assert (q.n, q.minimum, q.p25, q.p50, q.p75, q.maximum) == (
        3,
        pytest.approx(5.0),
        pytest.approx(12.5),
        pytest.approx(20.0),
        pytest.approx(60.0),
        pytest.approx(100.0),
    )

    for bad, match in (
        (frame.clear(), "empty"),
        (pl.DataFrame({"prompt_tokens": [None], "transferred_tokens": [[1]]}), "nulls"),
        (
            pl.DataFrame({"prompt_tokens": [100], "transferred_tokens": [[]]}),
            "empty transferred_tokens",
        ),
        (pl.DataFrame({"prompt_tokens": [100], "transferred_tokens": [[101]]}), "outside"),
        (pl.DataFrame({"prompt_tokens": [100], "transferred_tokens": [[100]]}), "positive"),
    ):
        with pytest.raises(ValueError, match=match):
            extract_handoff_sizes(bad)

    for path, match in (
        (_write_parquet(tmp_path, "mmlu", [1.0], native_from=None), "not Q-handoff"),
        (_write_parquet(tmp_path, "old", [1.0], schema_version="5", native_from="Q:"), "schema"),
        (_write_parquet(tmp_path, "nc", [1.0], commit="", native_from="Q:"), "missing commit"),
    ):
        with pytest.raises(ValueError, match=match):
            load_handoff_task(path)

    results = tmp_path / "results"
    handoff_dir = results / "benchmarks/pair/qh"
    for idx, task in enumerate(t for t in TASK_LAYOUT if t.handoff):
        prompts = [1000, 1200, 1500, 2000]
        recomp = [10 + idx * 10, 20 + idx * 15, 40 + idx * 20, 80 + idx * 30]
        choices = 4 if not task.generative else 1
        _write_parquet(
            handoff_dir,
            task.key,
            [1.0] * len(prompts),
            native_from="Q:",
            prompt_tokens=prompts,
            transferred_tokens=[[p - r] * choices for p, r in zip(prompts, recomp, strict=True)],
        )
    spec = HandoffFigure(name="synthetic_handoff", title="Question-Handoff", handoff_dir="pair/qh")
    assert [e.task.key for e in collect_handoff_stats(spec, results)] == [
        t.key for t in TASK_LAYOUT if t.handoff
    ]
    assert capsys.readouterr().out == ""

    plots_main(["--list"])
    listed = capsys.readouterr().out.splitlines()
    assert {
        "handoff_sizes_qwen3",
        "vllm_workloads_qwen3-32b",
    } <= set(listed)

    from experiments.plots.handoff import plot_handoff_figure

    out = plot_handoff_figure(spec, results, tmp_path / "figs")
    assert out.exists()
    assert out.stat().st_size > 1000


# A paper figure is skipped by default until its results are pulled, then renders from them.
def test_paper_figures_wait_for_their_results(tmp_path: Path) -> None:
    from experiments.plots.paper import (
        PAPER_FIGURES,
        RUNS,
        paper_figure_available,
        plot_paper_figure,
    )
    from experiments.tasks import TASKS

    final = next(figure for figure in PAPER_FIGURES if figure.name == "paper_final_transfer")
    assert not paper_figure_available(final, tmp_path)
    for run in ("4b", "32b", "up", "up-handoff", "down"):
        directory = tmp_path / "benchmarks" / RUNS[run]
        directory.mkdir(parents=True)
        for task in TASKS[:2]:
            pl.DataFrame({"score": [0.0, 1.0]}).write_parquet(directory / f"{task.task}.parquet")
    assert paper_figure_available(final, tmp_path)
    path = plot_paper_figure(final, tmp_path, tmp_path / "figs")
    assert path.exists()
    assert path.with_suffix(".png").exists()
