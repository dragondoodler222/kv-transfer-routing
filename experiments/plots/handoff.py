# Question-handoff recompute size SVG plots (prompt share and token counts).

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.legend_handler import HandlerBase, HandlerLine2D
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.plots.benchmarks import TASK_LAYOUT, TaskDisplay, load_task
from experiments.plots.style import (
    EDGE,
    HANDOFF_COLOR,
    INK,
    MUTED,
    apply_log_ticks,
    apply_style,
    format_log_tick,
    save_svg,
    warn_mixed_commits,
)

HANDOFF_COLUMNS = ("prompt_tokens", "transferred_tokens")
SHARE_TICKS: tuple[float, ...] = (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)
TOKEN_TICKS: tuple[float, ...] = (5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)


@dataclass(frozen=True)
class HandoffFigure:
    name: str
    title: str
    handoff_dir: str


@dataclass(frozen=True)
class Quantiles:
    n: int
    minimum: float
    p5: float
    p25: float
    p50: float
    p75: float
    p95: float
    maximum: float


@dataclass(frozen=True)
class TaskHandoff:
    task: TaskDisplay
    share_pct: Quantiles
    recomputed_tokens: Quantiles


def summarize_quantiles(values: np.ndarray) -> Quantiles:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("cannot summarize an empty distribution")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("distribution values must be finite and positive")
    p5, p25, p50, p75, p95 = (float(x) for x in np.percentile(arr, [5, 25, 50, 75, 95]))
    return Quantiles(int(arr.size), float(arr.min()), p5, p25, p50, p75, p95, float(arr.max()))


def extract_handoff_sizes(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if frame.is_empty():
        raise ValueError("handoff record frame is empty")
    if frame["prompt_tokens"].null_count() > 0:
        raise ValueError("prompt_tokens contains nulls")
    prompt_tokens = frame["prompt_tokens"].to_numpy().astype(np.float64)
    if not np.all(np.isfinite(prompt_tokens)) or np.any(prompt_tokens <= 0.0):
        raise ValueError("prompt_tokens must be finite and positive")
    stats = frame.select(
        n=pl.col("transferred_tokens").list.len(),
        lo=pl.col("transferred_tokens").list.min().cast(pl.Float64),
        hi=pl.col("transferred_tokens").list.max().cast(pl.Float64),
        mean=pl.col("transferred_tokens").list.mean().cast(pl.Float64),
    )
    if (stats["n"] == 0).any() or stats["n"].null_count() > 0:
        raise ValueError("handoff frame has empty transferred_tokens")
    lo = stats["lo"].to_numpy()
    hi = stats["hi"].to_numpy()
    transferred = stats["mean"].to_numpy()
    if (
        not (
            np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(np.isfinite(transferred))
        )
        or np.any(lo < 0.0)
        or np.any(hi > prompt_tokens)
    ):
        raise ValueError("transferred_tokens outside [0, prompt_tokens]")
    recomputed = prompt_tokens - transferred
    if np.any(recomputed <= 0.0):
        raise ValueError("recomputed tokens must be positive under handoff")
    return 100.0 * recomputed / prompt_tokens, recomputed


def load_handoff_task(path: Path) -> tuple[pl.DataFrame, str]:
    loaded = load_task(path, columns=HANDOFF_COLUMNS)
    if loaded.native_from is None:
        raise ValueError(f"{path} has native_from=None (not Q-handoff)")
    return loaded.frame, loaded.commit


def collect_handoff_stats(spec: HandoffFigure, results: Path) -> list[TaskHandoff]:
    root = results / "benchmarks" / spec.handoff_dir
    stats: list[TaskHandoff] = []
    commits: set[str] = set()
    for task in TASK_LAYOUT:
        if not task.handoff:
            continue
        frame, commit = load_handoff_task(root / f"{task.key}.parquet")
        commits.add(commit)
        share_pct, recomputed = extract_handoff_sizes(frame)
        stats.append(
            TaskHandoff(task, summarize_quantiles(share_pct), summarize_quantiles(recomputed))
        )
    warn_mixed_commits(spec.name, commits)
    return stats


def _draw_whisker_panel(
    ax: Axes,
    stats: Sequence[TaskHandoff],
    quantiles_of: Callable[[TaskHandoff], Quantiles],
    format_median: Callable[[float], str],
    title: str,
    ylabel: str,
    ticks: tuple[float, ...],
    tick_formatter: Callable[[float, int], str],
    upper_cap: float | None = None,
) -> None:
    if not stats:
        raise ValueError("no handoff tasks to plot")
    qs = [quantiles_of(entry) for entry in stats]
    xs = np.arange(len(qs), dtype=np.float64)
    bxp_stats = [
        {"whislo": q.p5, "q1": q.p25, "med": q.p50, "q3": q.p75, "whishi": q.p95} for q in qs
    ]
    ax.bxp(
        bxp_stats,
        positions=xs,
        widths=0.32,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": HANDOFF_COLOR, "edgecolor": EDGE, "linewidth": 0.65, "zorder": 4},
        medianprops={"color": INK, "linewidth": 1.5, "solid_capstyle": "butt", "zorder": 5},
        whiskerprops={"color": INK, "linewidth": 1.05, "zorder": 3},
        capprops={"color": INK, "linewidth": 1.0, "zorder": 3},
    )
    ax.vlines(
        xs,
        [q.minimum for q in qs],
        [q.p5 for q in qs],
        color=MUTED,
        linestyles=":",
        lw=0.85,
        zorder=2,
    )
    ax.vlines(
        xs,
        [q.p95 for q in qs],
        [q.maximum for q in qs],
        color=MUTED,
        linestyles=":",
        lw=0.85,
        zorder=2,
    )
    extrema_x = np.concatenate([xs, xs])
    extrema_y = [q.minimum for q in qs] + [q.maximum for q in qs]
    ax.scatter(
        extrema_x, extrema_y, marker="D", s=18, facecolor="white", edgecolor=INK, lw=0.9, zorder=6
    )
    for x, q in zip(xs, qs, strict=True):
        ax.text(
            float(x) + 0.205,
            q.p50,
            format_median(q.p50),
            ha="left",
            va="center",
            fontsize=7.6,
            color=INK,
            zorder=7,
        )
    hi = max(q.maximum for q in qs) * 1.6
    if upper_cap is not None:
        hi = min(hi, upper_cap)
    apply_log_ticks(ax, min(q.minimum for q in qs) * 0.68, hi, ticks, tick_formatter)
    ax.set_xticks(xs)
    ax.set_xticklabels(
        [f"{e.task.label}\n(n={q.n:,})" for e, q in zip(stats, qs, strict=True)], fontsize=8.6
    )
    ax.set_xlim(-0.46, len(stats) - 0.24)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=7)


def _legend_handles() -> tuple[list[Patch | Line2D], dict[Line2D, HandlerBase]]:
    whisker = Line2D([0], [0], color=INK, lw=1.05, marker="|", markersize=5.5, label="p5-p95")
    handles: list[Patch | Line2D] = [
        Patch(facecolor=HANDOFF_COLOR, edgecolor=EDGE, lw=0.65, label="p25-p75"),
        Line2D([0], [0], color=INK, lw=1.6, label="Median"),
        whisker,
        Line2D(
            [0],
            [0],
            color=MUTED,
            linestyle=":",
            lw=0.85,
            marker="D",
            markersize=4.0,
            markerfacecolor="white",
            markeredgecolor=INK,
            markeredgewidth=0.9,
            label="Min / max",
        ),
    ]
    return handles, {whisker: HandlerLine2D(numpoints=2)}


def plot_handoff_figure(spec: HandoffFigure, results: Path, out_dir: Path) -> Path:
    apply_style()
    stats = collect_handoff_stats(spec, results)
    fig, (ax_share, ax_tokens) = plt.subplots(1, 2, figsize=(10.2, 3.95))
    _draw_whisker_panel(
        ax_share,
        stats,
        lambda s: s.share_pct,
        lambda v: f"{v:.2f}%" if v < 1.0 else f"{v:.1f}%",
        "(a) Share of Prompt Recomputed",
        "Recomputed prompt share (%)",
        SHARE_TICKS,
        lambda v, p: f"{format_log_tick(v, p)}%",
        upper_cap=122.0,
    )
    _draw_whisker_panel(
        ax_tokens,
        stats,
        lambda s: s.recomputed_tokens,
        lambda v: f"{round(v):,}",
        "(b) Recomputed Tokens",
        "Recomputed tokens",
        TOKEN_TICKS,
        format_log_tick,
    )
    handles, handler_map = _legend_handles()
    fig.suptitle(spec.title, y=0.98, fontsize=11.8, color=INK)
    fig.legend(
        handles=handles,
        handler_map=handler_map,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=len(handles),
        columnspacing=1.4,
        handlelength=1.5,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87), w_pad=1.6)
    return save_svg(fig, out_dir / f"{spec.name}.svg")
