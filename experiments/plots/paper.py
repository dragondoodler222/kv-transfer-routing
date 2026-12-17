# The paper's figures, as PDF and PNG: Qwen3-4B <-> Qwen3-32B transfer from saved benchmark records
# and mapper fit histories. Extensions add theirs through a PAPER_FIGURES table of the same type.

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.typing import RcKeyType

from experiments.tasks import TASKS

STYLE: dict[RcKeyType, Any] = {
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "figure.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
}
TASK_NAMES = {
    "arc_challenge": "ARC-C",
    "babilong_16k": "BABILong 16k",
    "babilong_32k": "BABILong 32k",
    "coqa_local": "CoQA",
    "gsm8k_cot": "GSM8K",
    "gsm_infinite_16k": "GSM-Inf 16k",
    "gsm_infinite_32k": "GSM-Inf 32k",
    "hellaswag": "HellaSwag",
    "longbench2_cot": "LB2 CoT",
    "longbench2_mc": "LB2 MC",
    "longbench_hotpotqa": "HotpotQA",
    "mmlu": "MMLU",
    "mmlu_pro": "MMLU-Pro",
    "quality_mc": "QuALITY",
    "winogrande": "WinoGrande",
}
D3 = "recolor-d3-k8-lam0.01-stride4-tokens2M-kl-r16-d3-tokens50M-"
D2 = "ridge-d2-k8-lam0.01-stride4-tokens2M-kl-r16-d2-tokens10M"
UP_RECIPE = f"{D3}best-loss-bias-qh-mixed-src-full"
DOWN_RECIPE = f"{D3}best-loss-bias-qh-mixed-tchr-src-tgt-attn-native0.5"
SMALL_RECIPE = f"{D3}best-first-token-bias"
# Benchmark runs under results/benchmarks/.
RUNS = {
    "4b": "qwen3-4b/native_b200",
    "32b": "qwen3-32b/native_b200",
    "1.7b": "qwen3-1.7b/native_b200",
    "up": f"qwen3-4b_qwen3-32b/{UP_RECIPE}_b200",
    "up-handoff": f"qwen3-4b_qwen3-32b/{UP_RECIPE}-question_b200",
    "down": f"qwen3-32b_qwen3-4b/{DOWN_RECIPE}_b200",
    "down-handoff": f"qwen3-32b_qwen3-4b/{DOWN_RECIPE}-question_b200",
    "ridge": f"qwen3-1.7b_qwen3-32b/{D2}_b200",
    "ridge-key-norm": f"qwen3-1.7b_qwen3-32b/{D2}-knorm_b200",
    "frozen": f"qwen3-1.7b_qwen3-32b/{SMALL_RECIPE}_b200",
    "lora": f"qwen3-1.7b_qwen3-32b/{SMALL_RECIPE}-src-lora-r64_b200",
    "full": f"qwen3-1.7b_qwen3-32b/{SMALL_RECIPE}-src-full_b200",
}
# Mapper fit histories under results/fits/.
FITS = {
    "up": f"qwen3-4b_qwen3-32b/{UP_RECIPE}_b200.json",
    "down": f"qwen3-32b_qwen3-4b/{DOWN_RECIPE}_b200.json",
    "frozen": f"qwen3-1.7b_qwen3-32b/{SMALL_RECIPE}_b200.json",
    "lora": f"qwen3-1.7b_qwen3-32b/{SMALL_RECIPE}-src-lora-r64_b200.json",
    "full": f"qwen3-1.7b_qwen3-32b/{SMALL_RECIPE}-src-full_b200.json",
}


# A figure drawn from results/, the paths under it that it reads, and its padding in font sizes.
@dataclass(frozen=True)
class PaperFigure:
    name: str
    inputs: tuple[str, ...]
    draw: Callable[[Path], Figure]
    pad: float = 1.08


def paper_figure_available(spec: PaperFigure, results: Path) -> bool:
    return all((results / path).exists() for path in spec.inputs)


def plot_paper_figure(spec: PaperFigure, results: Path, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        figure = spec.draw(results)
        figure.tight_layout(pad=spec.pad)
        path = out / f"{spec.name}.pdf"
        figure.savefig(path)
        figure.savefig(path.with_suffix(".png"))
    plt.close(figure)
    return path


# Each suite task's mean score in a benchmark run.
def task_scores(results: Path, run: str) -> dict[str, float]:
    directory = results / "benchmarks" / RUNS[run]
    files = [directory / f"{task.task}.parquet" for task in TASKS]
    files = [path for path in files if path.exists()]
    if not files:
        raise SystemExit(f"no records in {directory}: run make pull")
    scores = {path.stem: pl.read_parquet(path, columns=["score"])["score"] for path in files}
    return {task: float(score.to_numpy().mean()) for task, score in scores.items()}


def mean_score(scores: dict[str, float], tasks: Sequence[str]) -> float:
    return float(np.mean([scores[task] for task in tasks]))


def fit_history(results: Path, fit: str) -> list[dict[str, Any]]:
    return json.loads((results / "fits" / FITS[fit]).read_text())["history"]


def by_name(tasks: Sequence[str]) -> list[str]:
    return sorted(tasks, key=lambda task: TASK_NAMES[task])


# Per-task bars of several runs with their mean last, beyond a dotted divider.
def task_bars(
    ax: Axes,
    scores: dict[str, dict[str, float]],
    arms: Sequence[tuple[str, str, str]],
    tasks: list[str],
) -> None:
    x = np.arange(len(tasks) + 1)
    width = 0.8 / len(arms)
    for i, (run, label, color) in enumerate(arms):
        heights = [scores[run][task] for task in tasks] + [mean_score(scores[run], tasks)]
        ax.bar(x + (i - (len(arms) - 1) / 2) * width, heights, width, label=label, color=color)
    ax.axvline(len(tasks) - 0.5, color="0.6", lw=0.6, ls=":")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)


# Whole-prompt transfer against question handoff on the tasks that hand off, in both directions.
def question_handoff(results: Path) -> Figure:
    runs = ("4b", "32b", "up", "up-handoff", "down", "down-handoff")
    scores = {run: task_scores(results, run) for run in runs}
    tasks = by_name(list(scores["up-handoff"]))
    figure, axes = plt.subplots(2, 1, figsize=(6.75, 4.2), sharex=True)
    for ax, (title, transfer) in zip(
        axes,
        [
            ("Up: Qwen3-4B prefills, Qwen3-32B answers", "up"),
            ("Down: Qwen3-32B prefills, Qwen3-4B answers", "down"),
        ],
        strict=True,
    ):
        arms = [
            ("4b", "Qwen3-4B alone", "C7"),
            (transfer, "Whole-prompt transfer", "C0"),
            (f"{transfer}-handoff", "Question handoff", "C1"),
            ("32b", "Qwen3-32B alone", "C3"),
        ]
        task_bars(ax, scores, arms, tasks)
        ax.set_title(title, loc="left")
    axes[1].set_xticks(
        np.arange(len(tasks) + 1),
        [TASK_NAMES[t] for t in tasks] + ["Mean"],
        rotation=35,
        ha="right",
    )
    axes[0].legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.32))
    return figure


# Held-out KL over the residual's training, overall and by prompt length.
def kl_correction(results: Path) -> Figure:
    figure, axes = plt.subplots(1, 2, figsize=(4.6, 2.2), sharey=True)
    for ax, (title, fit) in zip(axes, [("4B → 32B", "up"), ("32B → 4B", "down")], strict=True):
        history = [row for row in fit_history(results, fit) if "kl_short" in row]
        steps = [row["step"] for row in history]
        for key, label, color in [
            ("kl_short", "Short (≤4k)", "C0"),
            ("kl_med", "Medium (≤16k)", "C1"),
            ("kl_long", "Long (≤31.5k)", "C2"),
            ("held_out", "All", "k"),
        ]:
            values = [row[key] for row in history]
            ax.plot(steps, values, marker="o", ms=2.5, lw=1.2, color=color, label=label)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Training step")
        ax.grid(True, which="major", lw=0.3, alpha=0.5)
    axes[0].set_ylabel("Held-out KL (nats/token)")
    axes[0].legend(frameon=False)
    return figure


# Mean-score bars with the two models alone as dashed references.
def score_bars(
    ax: Axes,
    scores: dict[str, dict[str, float]],
    arms: Sequence[tuple[str, str, str]],
    references: Sequence[tuple[str, str]],
    tasks: list[str],
) -> None:
    heights = [mean_score(scores[run], tasks) for run, _, _ in arms]
    ax.bar(range(len(arms)), heights, 0.6, color=[color for _, _, color in arms])
    for i, height in enumerate(heights):
        ax.text(i, height + 0.003, f"{height:.3f}", ha="center", fontsize=6.5)
    levels = [mean_score(scores[run], tasks) for run, _ in references]
    for level, (_, label) in zip(levels, references, strict=True):
        ax.axhline(level, color="0.4", ls="--", lw=0.8)
        ax.text(len(arms) - 0.5, level, label, ha="right", va="bottom", fontsize=6.5, color="0.3")
    ax.set_xticks(range(len(arms)), [label for _, label, _ in arms])
    ax.set_ylim(min(heights + levels) - 0.04, max(levels) + 0.03)


# Training the source with the mapper: frozen, LoRA and all weights, on Qwen3-1.7B -> Qwen3-32B.
def fine_tuning(results: Path) -> Figure:
    figure, axes = plt.subplots(1, 2, figsize=(4.6, 2.2), gridspec_kw={"width_ratios": [1.3, 1]})
    arms = [
        ("frozen", "Frozen", "C7"),
        ("lora", "LoRA (rank 64)", "C0"),
        ("full", "All weights", "C3"),
    ]
    ax = axes[0]
    for fit, label, color in arms:
        history = fit_history(results, fit)
        steps, kl = [row["step"] for row in history], [row["held_out"] for row in history]
        ax.plot(steps, kl, marker="o", ms=2.5, lw=1.2, color=color, label=label)
    ax.set_yscale("log")
    ax.set_title("1.7B → 32B: KL")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Held-out KL (nats/token)")
    ax.legend(frameon=False, title="Source", title_fontsize=7)
    ax.grid(True, which="major", lw=0.3, alpha=0.5)
    scores = {run: task_scores(results, run) for run in ("1.7b", "32b", "frozen", "lora", "full")}
    tasks = by_name(list(scores["full"]))
    bars = [
        ("frozen", "Frozen", "C7"),
        ("lora", "LoRA\n(rank 64)", "C0"),
        ("full", "All\nweights", "C3"),
    ]
    score_bars(axes[1], scores, bars, [("1.7b", "1.7B alone"), ("32b", "32B alone")], tasks)
    axes[1].set_title("1.7B → 32B: score")
    axes[1].set_ylabel(f"Mean score ({len(tasks)} tasks)")
    axes[1].set_xlabel("Source training")
    return figure


# Covariance matching: ridge against Recolor under KL training, on Qwen3-1.7B -> Qwen3-32B.
def covariance(results: Path) -> Figure:
    arms = [
        ("1.7b", "Qwen3-1.7B alone", "C7"),
        ("ridge", "Ridge + KL", "C0"),
        ("ridge-key-norm", "Ridge + KL + key norm", "C9"),
        ("frozen", "Recolor + KL", "C1"),
        ("32b", "Qwen3-32B alone", "C3"),
    ]
    scores = {run: task_scores(results, run) for run, _, _ in arms}
    tasks = by_name(list(scores["ridge"]))
    figure, ax = plt.subplots(figsize=(6.75, 2.3))
    task_bars(ax, scores, arms, tasks)
    ax.set_xticks(np.arange(len(tasks) + 1), [TASK_NAMES[t] for t in tasks] + ["Mean"])
    ax.set_title("Qwen3-1.7B → 32B, whole-prompt transfer", loc="left")
    ax.legend(ncol=5, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.3))
    return figure


# Each direction's final transfer between the models alone. Up hands off the question where a task
# can (whole-prompt transfer elsewhere); down transfers the whole prompt, since handoff hurts it.
def final_transfer(results: Path) -> Figure:
    scores = {run: task_scores(results, run) for run in ("4b", "32b", "up", "up-handoff", "down")}
    tasks = sorted(scores["up"])
    up = {task: scores["up-handoff"].get(task, scores["up"][task]) for task in tasks}
    bars = [
        ("Qwen3-4B\nalone", mean_score(scores["4b"], tasks), "C7"),
        ("Down\n32B → 4B", mean_score(scores["down"], tasks), "C0"),
        ("Up\n4B → 32B", mean_score(up, tasks), "C1"),
        ("Qwen3-32B\nalone", mean_score(scores["32b"], tasks), "C3"),
    ]
    figure, ax = plt.subplots(figsize=(3.25, 2.2))
    for i, (_, height, color) in enumerate(bars):
        ax.bar(i, height, 0.6, color=color)
        ax.text(i, height + 0.004, f"{height:.3f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(bars)), [label for label, _, _ in bars])
    ax.set_ylim(0.45, 0.68)
    ax.set_ylabel(f"Mean score ({len(tasks)} tasks)")
    ax.set_title("Final transfer quality")
    return figure


def _benchmarks(*runs: str) -> tuple[str, ...]:
    return tuple(f"benchmarks/{RUNS[run]}" for run in runs)


def _fits(*fits: str) -> tuple[str, ...]:
    return tuple(f"fits/{FITS[fit]}" for fit in fits)


PAPER_FIGURES: tuple[PaperFigure, ...] = (
    PaperFigure(
        "paper_question_handoff",
        _benchmarks("4b", "32b", "up", "up-handoff", "down", "down-handoff"),
        question_handoff,
    ),
    PaperFigure("paper_kl_correction", _fits("up", "down"), kl_correction),
    PaperFigure(
        "paper_fine_tuning",
        _fits("frozen", "lora", "full") + _benchmarks("1.7b", "32b", "frozen", "lora", "full"),
        fine_tuning,
    ),
    PaperFigure(
        "paper_covariance",
        _benchmarks("1.7b", "ridge", "ridge-key-norm", "frozen", "32b"),
        covariance,
    ),
    PaperFigure(
        "paper_final_transfer", _benchmarks("4b", "32b", "up", "up-handoff", "down"), final_transfer
    ),
)
