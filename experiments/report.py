# Prints saved benchmark scores, retention, and paired p-values from local results/.

from argparse import Namespace
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import polars as pl

from experiments.context import Context
from experiments.tasks import TASKS, arm_directories
from kvrelay.evaluation import records
from kvrelay.evaluation.records import task_runs
from kvrelay.evaluation.significance import paired_pvalue
from kvrelay.evaluation.suite import Benchmark
from kvrelay.routes import Route

# Native accuracy from arXiv 2608.03893 Table 13; large deviations flag broken protocols.
PUBLISHED = {
    "qwen3-8b": {
        "arc_challenge": 0.5683,
        "hellaswag": 0.7500,
        "winogrande": 0.6488,
        "mmlu": 0.7542,
        "gsm8k_cot": 0.9166,
    },
    "qwen3-14b": {
        "arc_challenge": 0.6049,
        "hellaswag": 0.7887,
        "winogrande": 0.6930,
        "mmlu": 0.7886,
        "gsm8k_cot": 0.9500,
    },
    "qwen3-32b": {
        "arc_challenge": 0.6101,
        "hellaswag": 0.8265,
        "winogrande": 0.7001,
        "mmlu": 0.8217,
        "gsm8k_cot": 0.9515,
    },
}
PUBLISHED_TOLERANCE = 0.05
UNPARSED = "[invalid]"


def run(context: Context, args: Namespace) -> None:
    paths = arm_directories(context, args.limit, args.question_handoff)
    transfer = paths.get(Route.TRANSFER)
    if transfer is not None and not task_runs(transfer):
        print(f"warning: no transfer results in {transfer}\n")
    # Skip published-accuracy comparison on --limit subsets.
    natives = None
    if args.limit is None:
        natives = {Route.SOURCE: context.pair.source.short, Route.TARGET: context.pair.target.short}
    report(paths, natives)


def report(directories: Mapping[Route, Path], natives: Mapping[Route, str] | None = None) -> None:
    saved = {route: task_runs(directory) for route, directory in directories.items()}
    rows, errors, warnings = [], [], []
    for route, directory in directories.items():
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.parquet")):
            if path.stem not in saved[route]:
                version = records.metadata(path).get("schema_version")
                warnings.append(
                    f"{route} {path.stem}: skipped schema version {version}"
                    f" (need {records.SCHEMA_VERSION})"
                )
    if not any(saved.values()):
        for warning in warnings:
            print(f"warning: {warning}")
        raise SystemExit(f"no results in {sorted(map(str, directories.values()))}")
    for task in TASKS:
        scores = {
            route: records.load(directory / f"{task.task}.parquet")
            for route, directory in directories.items()
            if task.task in saved[route]
        }
        # Skip retention/p-values when a task has broken records (duplicates or NaNs).
        problems = 0
        for route, frame in scores.items():
            for problem in broken(frame):
                errors.append(f"{route} {task.task}: {problem}")
                problems += 1
        if scores:
            rows.append(task_row(task, scores, warnings, compare=problems == 0))
        for route, frame in scores.items():
            unparsed = cast(float | None, (frame["response"] == UNPARSED).mean())
            if unparsed:
                warnings.append(f"{route} {task.task}: {unparsed:.1%} of answers unparsed")
            model = natives.get(route) if natives is not None else None
            expected = PUBLISHED.get(model, {}).get(task.task) if model is not None else None
            if expected is not None:
                actual = cast(float | None, frame["score"].mean())
                if actual is not None and abs(actual - expected) > PUBLISHED_TOLERANCE:
                    warnings.append(
                        f"native {model} {task.task}: {actual:.3f}, "
                        f"but the ridge paper reports {expected:.3f}"
                    )
    header = ["task", "metric", "n", "source", "target", "transfer", "fallback", "retention", "p"]
    with pl.Config(
        tbl_rows=-1,
        tbl_cols=-1,
        tbl_formatting="NOTHING",
        tbl_hide_column_data_types=True,
        tbl_hide_dataframe_shape=True,
    ):
        print(pl.DataFrame(rows, schema=header, orient="row"))
    commits: set[str] = set()
    for runs in saved.values():
        for run in runs.values():
            commits.add(run.commit)
    if len(commits) > 1:
        warnings.append(f"these results come from different commits: {sorted(commits)}")
    if warnings or errors:
        print()
    for warning in warnings:
        print(f"warning: {warning}")
    for error in errors:
        print(f"error: {error}")
    if errors:
        raise SystemExit(1)


def broken(frame: pl.DataFrame) -> list[str]:
    problems = []
    repeats = frame.height - frame.select("subtask", "question").n_unique()
    if repeats > 0:
        problems.append(f"{repeats} questions recorded more than once")
    choices = frame.filter(pl.col("answer").is_not_null())
    score = pl.col("score")
    checks = (
        (
            choices,
            (pl.col("answer") < 0) | (pl.col("answer") >= pl.col("choice_logprobs").list.len()),
            "answers outside their choices",
        ),
        (frame, score.is_null() | score.is_nan(), "scores missing or NaN"),
        (frame, score.is_not_nan() & ((score < 0) | (score > 1)), "scores out of range"),
        (choices, ~score.is_in([0.0, 1.0]), "multiple-choice scores that aren't 0 or 1"),
    )
    for table, condition, message in checks:
        count = table.filter(condition).height
        if count:
            problems.append(f"{count} {message}")
    return problems


def fallbacks(frame: pl.DataFrame | None) -> str:
    if frame is None:
        return "-"
    return str(frame["native_fallback"].sum())


# Pairs two arms' scores by question, sorted so the seeded permutation test is deterministic. Also
# returns how many questions only one arm answered.
def paired_scores(
    ours: pl.DataFrame, theirs: pl.DataFrame
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int, int]:
    key = ["subtask", "question"]
    paired = ours.join(theirs, on=key, suffix="_theirs").sort(key)
    if (paired["question_id"] != paired["question_id_theirs"]).any():
        raise ValueError("the arms answered different questions")
    alone = (ours.height - paired.height, theirs.height - paired.height)
    return paired["score"].to_numpy(), paired["score_theirs"].to_numpy(), *alone


def task_row(
    task: Benchmark,
    scores: Mapping[Route, pl.DataFrame],
    warnings: list[str],
    compare: bool = True,
) -> list[str]:
    means: list[str] = []
    for route in Route:
        if route not in scores:
            means.append("-")
            continue
        mean = cast(float | None, scores[route]["score"].mean())
        means.append("-" if mean is None else f"{mean:.3f}")
    n = max(len(frame) for frame in scores.values())
    row = [task.task, str(task.metric), str(n), *means, fallbacks(scores.get(Route.TRANSFER))]
    if not compare or Route.TRANSFER not in scores or Route.TARGET not in scores:
        return [*row, "-", "-"]
    try:
        ours, theirs, only_transfer, only_target = paired_scores(
            scores[Route.TRANSFER], scores[Route.TARGET]
        )
    except ValueError:
        raise SystemExit(f"{task.task}: the target answered other questions") from None
    if only_transfer or only_target:
        warnings.append(
            f"{task.task}: {len(ours)} questions paired, {only_transfer} only in the transfer "
            f"and {only_target} only in the target"
        )
    if not len(ours):
        return [*row, "-", "-"]
    retention = f"{ours.mean() / theirs.mean():.1%}" if theirs.mean() > 0 else "-"
    p = paired_pvalue(ours, theirs)
    return [*row, retention, "<1e-4" if p < 1e-4 else f"{p:.4f}"]
