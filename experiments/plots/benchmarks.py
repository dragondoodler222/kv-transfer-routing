# Benchmark accuracy SVG plots (one per pair, comparing full-prompt vs Q-handoff).

import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.patches import Patch

from experiments.plots.style import (
    EDGE,
    HANDOFF_COLOR,
    INK,
    MUTED,
    SOURCE_COLOR,
    TARGET_COLOR,
    TRANSFER_COLOR,
    apply_style,
    bar_offsets,
    draw_divider,
    save_svg,
    warn_mixed_commits,
)
from experiments.report import paired_scores
from experiments.tasks import TASKS, hands_off
from kvrelay.evaluation import records

WILSON_Z = 1.959963984540054


class BenchArm(StrEnum):
    SOURCE = "source"
    TRANSFER = "transfer"
    HANDOFF = "handoff"
    TARGET = "target"


@dataclass(frozen=True)
class BenchArmStyle:
    color: str
    default_label: str


BENCH_ARM_STYLES: dict[BenchArm, BenchArmStyle] = {
    BenchArm.SOURCE: BenchArmStyle(SOURCE_COLOR, "Source"),
    BenchArm.TRANSFER: BenchArmStyle(TRANSFER_COLOR, "Transfer"),
    BenchArm.HANDOFF: BenchArmStyle(HANDOFF_COLOR, "Transfer (Q-handoff)"),
    BenchArm.TARGET: BenchArmStyle(TARGET_COLOR, "Target"),
}


@dataclass(frozen=True)
class TaskDisplay:
    key: str
    label: str
    handoff: bool
    generative: bool


TASK_LABELS = {
    "arc_challenge": "ARC-C",
    "hellaswag": "HellaSwag",
    "winogrande": "WinoGrande",
    "mmlu": "MMLU",
    "gsm8k_cot": "GSM8K",
    "mmlu_pro": "MMLU-Pro",
    "longbench_hotpotqa": "HotpotQA",
    "coqa_local": "CoQA",
}
# TASKS lists the multiple-choice tasks first, and the figures keep that order.
TASK_LAYOUT: tuple[TaskDisplay, ...] = tuple(
    TaskDisplay(task.task, TASK_LABELS[task.task], hands_off(task.task), task.metric.generative)
    for task in TASKS
    if task.task in TASK_LABELS
)


@dataclass(frozen=True)
class BenchmarkFigure:
    name: str
    title: str
    source_label: str | None
    target_label: str
    source_dir: str | None
    target_dir: str
    transfer_dir: str
    handoff_dir: str

    def label_for(self, arm: BenchArm) -> str:
        if arm == BenchArm.SOURCE and self.source_label is not None:
            return self.source_label
        if arm == BenchArm.TARGET:
            return self.target_label
        return BENCH_ARM_STYLES[arm].default_label


@dataclass(frozen=True)
class LoadedTask:
    frame: pl.DataFrame
    native_from: str | None
    commit: str


@dataclass(frozen=True)
class BarStat:
    arm: BenchArm
    mean: float
    low: float
    high: float
    retention: float | None = None


# Use a Wilson score 95% CI for binary {0, 1} tasks and a seeded percentile bootstrap for
# continuous scores.
def mean_and_ci95(scores: np.ndarray, samples: int = 10_000) -> tuple[float, float, float]:
    values = np.asarray(scores, dtype=np.float64)
    n = values.size
    if n == 0:
        raise ValueError("cannot compute confidence interval on empty scores")
    mean = float(values.mean())
    if np.isin(values, (0.0, 1.0)).all():
        z2 = WILSON_Z * WILSON_Z
        denom = 1.0 + z2 / n
        center = (mean + z2 / (2.0 * n)) / denom
        half = WILSON_Z * float(np.sqrt((mean * (1.0 - mean) + z2 / (4.0 * n)) / n)) / denom
        low = max(0.0, center - half)
        high = min(1.0, center + half)
    else:
        rng = np.random.default_rng(0)
        idx = rng.integers(0, n, size=(samples, n))
        boot_means = values[idx].mean(axis=1)
        low, high = (float(x) for x in np.percentile(boot_means, [2.5, 97.5]))
    return mean, max(0.0, mean - low), max(0.0, high - mean)


# Figures need every question paired, unlike `report`, which warns and pairs what it can.
def paired_score_ratio(transfer: pl.DataFrame, target: pl.DataFrame) -> float:
    ours, theirs, only_transfer, only_target = paired_scores(transfer, target)
    if not len(ours):
        raise ValueError("no overlapping questions between transfer and target")
    if only_transfer or only_target:
        raise ValueError(
            f"unpaired questions: {len(ours)} matched of "
            f"{transfer.height} transfer and {target.height} target"
        )
    if theirs.mean() <= 0.0:
        raise ValueError("target score mean must be positive to compute retention")
    return float(ours.mean() / theirs.mean())


SCORE_COLUMNS = ["subtask", "question", "question_id", "score"]


def load_task(path: Path, columns: Sequence[str] = SCORE_COLUMNS) -> LoadedTask:
    if not path.is_file():
        raise FileNotFoundError(f"missing benchmark parquet: {path}")
    saved = records.metadata(path)
    version = saved.get("schema_version")
    if version != str(records.SCHEMA_VERSION):
        raise ValueError(
            f"{path} has schema version {version!r}, expected {records.SCHEMA_VERSION}"
        )
    run = json.loads(saved.get("run", "{}"))
    commit = str(run.get("commit") or "").strip()
    if not commit:
        raise ValueError(f"{path} is missing commit metadata")
    settings = json.loads(run.get("settings") or "{}")
    native_from = settings.get("native_from")
    frame = pl.read_parquet(path, columns=list(columns))
    return LoadedTask(frame, None if native_from is None else str(native_from), commit)


def _bar_stat(arm: BenchArm, frame: pl.DataFrame, target: pl.DataFrame | None = None) -> BarStat:
    mean, low, high = mean_and_ci95(frame["score"].to_numpy())
    retention = paired_score_ratio(frame, target) if target is not None else None
    return BarStat(arm, mean, low, high, retention=retention)


def collect_task_bars(
    spec: BenchmarkFigure,
    results: Path,
) -> list[tuple[TaskDisplay, list[BarStat]]]:
    root = results / "benchmarks"
    task_bars: list[tuple[TaskDisplay, list[BarStat]]] = []
    commits: set[str] = set()

    def load_arm(directory: str, task_key: str) -> pl.DataFrame:
        loaded = load_task(root / directory / f"{task_key}.parquet")
        commits.add(loaded.commit)
        return loaded.frame

    def load_transfer_arm(
        directory: str,
        task_key: str,
        *,
        expect_handoff: bool,
    ) -> pl.DataFrame | None:
        arm_name = "handoff" if expect_handoff else "transfer"
        path = root / directory / f"{task_key}.parquet"
        if not path.is_file():
            print(f"warning: missing {arm_name} parquet {path}; omitting {arm_name} bar")
            return None
        loaded = load_task(path)
        if (loaded.native_from is not None) != expect_handoff:
            expected = "Q-handoff" if expect_handoff else "full-prompt transfer"
            print(
                f"warning: {path} has native_from={loaded.native_from!r} "
                f"(not {expected}); omitting {arm_name} bar"
            )
            return None
        commits.add(loaded.commit)
        return loaded.frame

    for task in TASK_LAYOUT:
        target_df = load_arm(spec.target_dir, task.key)
        bars: list[BarStat] = []

        if spec.source_dir is not None:
            bars.append(_bar_stat(BenchArm.SOURCE, load_arm(spec.source_dir, task.key)))

        transfer_df = load_transfer_arm(spec.transfer_dir, task.key, expect_handoff=False)
        if transfer_df is not None:
            bars.append(_bar_stat(BenchArm.TRANSFER, transfer_df, target=target_df))

        if task.handoff:
            handoff_df = load_transfer_arm(spec.handoff_dir, task.key, expect_handoff=True)
            if handoff_df is not None:
                bars.append(_bar_stat(BenchArm.HANDOFF, handoff_df, target=target_df))

        bars.append(_bar_stat(BenchArm.TARGET, target_df))
        task_bars.append((task, bars))

    warn_mixed_commits(spec.name, commits)
    return task_bars


def _generative_boundary(tasks: tuple[TaskDisplay, ...]) -> int | None:
    for idx in range(len(tasks) - 1):
        if not tasks[idx].generative and tasks[idx + 1].generative:
            return idx + 1
    return None


def plot_benchmark_figure(
    spec: BenchmarkFigure,
    results: Path,
    out_dir: Path,
) -> Path:
    apply_style()
    task_bars = collect_task_bars(spec, results)

    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    bar_width = 0.215 if spec.source_dir is not None else 0.275
    centers = np.arange(len(task_bars), dtype=np.float64)
    present_arms: set[BenchArm] = set()

    for idx, (_, bars) in enumerate(task_bars):
        offsets = bar_offsets(len(bars), bar_width)
        for bar, offset in zip(bars, offsets, strict=True):
            present_arms.add(bar.arm)
            x = float(centers[idx] + offset)
            ax.bar(
                x,
                bar.mean,
                width=bar_width * 0.92,
                color=BENCH_ARM_STYLES[bar.arm].color,
                edgecolor=EDGE,
                linewidth=0.55,
                zorder=3,
            )
            ax.errorbar(
                x,
                bar.mean,
                yerr=[[bar.low], [bar.high]],
                fmt="none",
                ecolor=INK,
                elinewidth=1.0,
                capsize=2.4,
                capthick=0.9,
                zorder=4,
            )
            if bar.retention is not None:
                ax.text(
                    x,
                    bar.mean + bar.high + 0.016,
                    f"{bar.retention * 100:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color=INK,
                    zorder=5,
                )

    split = _generative_boundary(TASK_LAYOUT)
    if split is not None:
        draw_divider(ax, split - 0.5)
        groups = (
            ((split - 1) / 2.0, "Multiple choice"),
            ((split + len(TASK_LAYOUT) - 1) / 2.0, "Generative"),
        )
        for center, label in groups:
            ax.text(
                center,
                -0.145,
                label,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=8.5,
                color=MUTED,
            )

    ax.set_xticks(centers)
    ax.set_xticklabels([task.label for task, _ in task_bars])
    ax.set_xlim(-0.5, len(task_bars) - 0.5)
    ax.set_ylim(0.0, 1.13)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Score")
    ax.set_title(spec.title, pad=25, fontsize=11.5)

    handles = [
        Patch(
            facecolor=BENCH_ARM_STYLES[arm].color,
            edgecolor=EDGE,
            linewidth=0.55,
            label=spec.label_for(arm),
        )
        for arm in BenchArm
        if arm in present_arms
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=len(handles),
        columnspacing=1.3,
        handlelength=1.1,
    )

    fig.tight_layout()
    return save_svg(fig, out_dir / f"{spec.name}.svg")
