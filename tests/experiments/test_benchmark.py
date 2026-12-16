import re
from dataclasses import replace
from functools import partial
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from digests import digest

import experiments.tasks
from experiments.benchmark import Arm, check_questions, plan, replaced
from experiments.config import load_pair
from experiments.context import Context, StaleOutputError
from experiments.report import report
from experiments.tasks import (
    QUESTION_STARTS,
    RECORD_VERSIONS,
    TASKS,
    benchmark_tasks,
    task_settings,
)
from helpers import IDENTITY, id_tokenizer, record, task_run
from kvrelay.evaluation.records import ResultDir, RouteInfo
from kvrelay.routes import Route
from kvrelay.text import ModelText, native_tokens

TASK_NAMES = [t.task for t in TASKS]
A, B = TASK_NAMES[:2]


def arms(tmp_path: Path, transfer: str = "s", context: Context | None = None) -> dict[Route, Arm]:
    redo = None if context is None else partial(context.replaces, identity=IDENTITY, quiet=True)

    def arm(route: Route, settings: str) -> Arm:
        results = ResultDir(tmp_path / route, IDENTITY, RouteInfo("native", "a", "a"), redo)
        return Arm(results, dict.fromkeys(TASK_NAMES, settings))

    return {
        Route.SOURCE: arm(Route.SOURCE, "s"),
        Route.TARGET: arm(Route.TARGET, "s"),
        Route.TRANSFER: arm(Route.TRANSFER, transfer),
    }


# Pinned digests guard saved results and capture settings against drift.
def test_task_settings_keep_their_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(experiments.tasks, "version", lambda _: "0.4.0")
    assert digest(task_settings(None, {})) == "c1e3aaa97faa6308"
    assert digest(task_settings(20, {})) == "5ef79671a6308d66"
    assert digest(task_settings(20, {"mapper_fit": "f"}, handoff=True)) == "a72527fb9f432871"
    assert task_settings(None, {})["gsm8k_cot"] == (
        '{"lm_eval": "0.4.0", "task": "gsm8k_cot", "metric": "exact_match", "num_fewshot": 8, '
        '"limit": null, "filter": "flexible-extract", "max_gen_toks": 2048, "chat": false, '
        '"native_from": null}'
    )


def test_question_handoff_is_opt_in_for_every_task() -> None:
    assert all(task.native_from is None for task in benchmark_tasks(None))
    assert {task.task: task.native_from for task in benchmark_tasks(None, handoff=True)} == {
        task.task: QUESTION_STARTS.get(task.task) for task in TASKS
    }


def test_result_versions_reach_only_their_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(experiments.tasks, "version", lambda _: "0.4.0")
    prompts = task_settings(None, {})
    scored = task_settings(None, {}, records=True)
    assert {task for task in prompts if prompts[task] != scored[task]} == set(RECORD_VERSIONS)
    assert '"scoring": "official"' in scored["coqa_local"]


def test_mmlu_hands_off_after_the_last_worked_answer() -> None:
    worked = "1 2\nA. 3\nB. 4\nC. 5\nD. 6\nAnswer: B\n\n"
    question = "7\n\n8\nA. 1\nB. 2\nC. 3\nD. 4\nAnswer:"
    context = "0\n\n" + worked + worked + question
    text = ModelText(id_tokenizer(), [0])
    ids = text.prompt(context)
    required = native_tokens(text, context, ids, False, QUESTION_STARTS["mmlu"])
    assert required == len(text.prompt(question))


def test_plans_missing_and_stale_tasks(tmp_path: Path) -> None:
    every = arms(tmp_path)
    assert plan(every, list(Route), None) == {task: set(Route) for task in TASK_NAMES}
    every[Route.TARGET].results.save(A, task_run(), [record(A, 0)])
    every[Route.SOURCE].results.save(A, task_run(settings="old"), [record(A, 0)])
    every[Route.TRANSFER].results.save(B, task_run(), [record(B, 0)])
    todo = plan(every, list(Route), None)
    assert todo[A] == {Route.SOURCE, Route.TRANSFER}
    assert todo[B] == {Route.SOURCE, Route.TARGET}
    only_transfer = plan(every, [Route.TRANSFER], None)
    assert only_transfer[A] == {Route.TRANSFER}
    assert only_transfer[B] == set()


def test_transfers_missing_router_features_rerun(tmp_path: Path) -> None:
    every = arms(tmp_path)
    for route in Route:
        every[route].results.save(A, task_run(), [record(A, 0)])
        every[route].results.save(B, task_run(), [record(B, 0)])
    todo = plan(every, list(Route), {A, B}, lacks=lambda task: task == A)
    assert todo[A] == {Route.TRANSFER}
    assert todo[B] == set()


def test_replace_reruns_only_stale_tasks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pair = load_pair("qwen3-1.7b-32b")
    every = arms(tmp_path, context=Context(pair))
    every[Route.TARGET].results.save(A, task_run(), [record(A, 0)])
    other = ResultDir(tmp_path / Route.TARGET, IDENTITY | {"gpu": "H100"}, RouteInfo("n", "a", "a"))
    other.save(B, task_run(), [record(B, 0)])
    with pytest.raises(StaleOutputError, match=rf"{B}\.parquet was made with other settings"):
        plan(every, list(Route), None)

    context = Context(pair, replace=True)
    replacing = arms(tmp_path, context=context)
    todo = plan(replacing, [Route.TARGET], None)
    assert Route.TARGET not in todo[A]
    assert Route.TARGET in todo[B]
    assert capsys.readouterr().out == ""
    replaced(context, replacing, {A: set(), B: set()})
    assert capsys.readouterr().out == ""
    replaced(context, replacing, todo)
    printed = capsys.readouterr().out
    assert f"replacing {tmp_path / Route.TARGET / B}.parquet" in printed
    assert "gpu: 'H100', want 'B200'" in printed
    replacing[Route.TARGET].results.save(B, task_run(), [record(B, 1)])
    assert set(every[Route.TARGET].results.tasks()) == {A, B}


def test_old_schema_records_rerun_and_fallbacks_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    every = arms(tmp_path)
    for route in Route:
        every[route].results.save(A, task_run(), [record(A, 0), record(A, 1)])
    path = every[Route.TRANSFER].results.directory / f"{A}.parquet"
    table = pq.read_table(path).drop_columns(["native_fallback"])
    old = {**(table.schema.metadata or {}), b"schema_version": b"6"}
    pq.write_table(table.replace_schema_metadata(old), path)
    assert plan(every, list(Route), None)[A] == {Route.TRANSFER}
    report({route: arm.results.directory for route, arm in every.items()})
    assert "skipped schema version 6" in capsys.readouterr().out
    fallback = replace(record(A, 1), native_fallback=True)
    every[Route.TRANSFER].results.save(A, task_run(), [record(A, 0), fallback])
    report({route: arm.results.directory for route, arm in every.items()})
    row = next(c for line in capsys.readouterr().out.splitlines() if (c := line.split())[:1] == [A])
    assert row[6] == "1"


def test_plans_transfers_after_a_refit(tmp_path: Path) -> None:
    every = arms(tmp_path, transfer="refit")
    every[Route.TRANSFER].results.save(A, task_run(), [record(A, 0)])
    assert plan(every, list(Route), None)[A] == set(Route)


def test_tasks_filter_without_rerunning_saved_arms(tmp_path: Path) -> None:
    every = arms(tmp_path)
    every[Route.TARGET].results.save(A, task_run(), [record(A, 0)])
    todo = plan(every, list(Route), {A})
    assert todo[A] == {Route.SOURCE, Route.TRANSFER}
    assert not any(todo[task] for task in TASK_NAMES if task != A)
    every[Route.SOURCE].results.save(A, task_run(), [record(A, 0)])
    every[Route.TRANSFER].results.save(A, task_run(), [record(A, 0)])
    assert not any(plan(every, list(Route), {A}).values())


def test_checks_questions_against_saved_arms(tmp_path: Path) -> None:
    every = arms(tmp_path)
    every[Route.TARGET].results.save(A, task_run(), [record(A, 0), record(A, 1)])
    every[Route.SOURCE].results.save(A, task_run(settings="old"), [record(A, 5)])
    check_questions(A, {Route.TRANSFER: [record(A, 1), record(A, 0)]}, every)
    with pytest.raises(SystemExit, match="target records answered other questions"):
        check_questions(A, {Route.TRANSFER: [record(A, 0)]}, every)


def test_reports_saved_results(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    every = arms(tmp_path)
    every[Route.TARGET].results.save(A, task_run(), [record(A, 0, 1.0), record(A, 1, 0.0)])
    every[Route.TRANSFER].results.save(A, task_run(commit="d"), [record(A, 0, 1.0)])
    report({route: arm.results.directory for route, arm in every.items()})
    lines = capsys.readouterr().out.splitlines()
    row = next(cells for line in lines if (cells := line.split())[:1] == [A])
    assert row[3:] == ["-", "0.500", "1.000", "0", "100.0%", "1.0000"]
    assert any("different commits" in line for line in lines)
    with pytest.raises(SystemExit, match="no results"):
        report({Route.SOURCE: tmp_path / "nothing"})


def test_report_checks_records(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    every = arms(tmp_path)
    repeated = [record(A, 0), record(A, 0)]
    every[Route.TARGET].results.save(A, task_run(), repeated)
    generated = [
        replace(record(B, question), answer=None, choice_logprobs=None, response=response)
        for question, response in enumerate(["[invalid]", "42"])
    ]
    every[Route.TRANSFER].results.save(B, task_run(), generated)
    with pytest.raises(SystemExit):
        report({route: arm.results.directory for route, arm in every.items()})
    lines = capsys.readouterr().out.splitlines()
    assert f"error: target {A}: 1 questions recorded more than once" in lines
    assert f"warning: transfer {B}: 50.0% of answers unparsed" in lines


def test_report_pairs_in_order_and_names_gaps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    every = arms(tmp_path)
    every[Route.TARGET].results.save(A, task_run(), [record(A, q, 1.0) for q in (2, 0, 1)])
    every[Route.TRANSFER].results.save(A, task_run(), [record(A, q, 1.0) for q in (1, 0, 3)])
    report({route: arm.results.directory for route, arm in every.items()})
    lines = capsys.readouterr().out.splitlines()
    assert f"warning: {A}: 2 questions paired, 1 only in the transfer and 1 only in the target" in (
        lines
    )
    every[Route.TRANSFER].results.save(B, task_run(), [record(B, 0, float("nan"))])
    every[Route.TARGET].results.save(B, task_run(), [record(B, 0, 1.0)])
    with pytest.raises(SystemExit):
        report({route: arm.results.directory for route, arm in every.items()})
    lines = capsys.readouterr().out.splitlines()
    assert f"error: transfer {B}: 1 scores missing or NaN" in lines
    row = next(cells for line in lines if (cells := line.split())[:1] == [B])
    assert row[-2:] == ["-", "-"]


def test_compare_keeps_unmatched_benchmarks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from experiments.compare_records import main as compare

    ours = ResultDir(tmp_path / "ours", IDENTITY, RouteInfo("native", "a", "a"))
    theirs = ResultDir(tmp_path / "theirs", IDENTITY, RouteInfo("native", "a", "a"))
    ours.save(A, task_run(), [record(A, 0), record(A, 1)])
    theirs.save(A, task_run(), [record(A, 1, 0.0)])
    ours.save(B, task_run(), [record(B, 0)])
    compare(tmp_path / "ours" / f"{A}.parquet", tmp_path / "theirs" / f"{A}.parquet")
    compare(tmp_path / "ours" / f"{B}.parquet", tmp_path / "theirs" / f"{A}.parquet")
    printed = capsys.readouterr().out
    cells: list[list[str]] = []
    for line in printed.splitlines():
        if A in line or B in line:
            cells.append([cell.strip() for cell in re.split("[│┆]", line)[1:-1]])
    assert cells[0] == [A, "1", "1.0000", "0.0000", "0.0000", "1", "0"]
    assert [cells[1][0], cells[1][1], cells[1][-2], cells[1][-1]] == [A, "0", "0", "1"]
    assert [cells[2][0], cells[2][1], cells[2][-2], cells[2][-1]] == [B, "0", "1", "0"]
