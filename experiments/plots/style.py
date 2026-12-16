# Shared color palette, matplotlib styling, log-axis helpers, and SVG export for experiment plots.

from collections.abc import Callable, Collection, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

SOURCE_COLOR = "#b4bac2"
TARGET_COLOR = "#2f3540"
TRANSFER_COLOR = "#4c72b0"
HANDOFF_COLOR = "#55a868"
DISAGG_COLOR = "#55a868"
VLLM_COLOR = "#dd8452"

STAGE_COLORS = {
    "export": "#8e96a0",
    "queue": "#dd8452",
    "transfer": "#c44e52",
    "map": "#4c72b0",
    "first_token": "#55a868",
}

INK = "#1a1a1a"
MUTED = "#555555"
EDGE = "#262626"
GRID = "#e6e6e6"
DIVIDER = "#cccccc"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": EDGE,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.55,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Helvetica", "Arial"],
            "font.size": 10.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "normal",
            "axes.titlecolor": INK,
            "axes.labelsize": 10.5,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "hatch.linewidth": 0.6,
            # Keep text as selectable SVG text elements instead of path outlines.
            "svg.fonttype": "none",
        }
    )


def bar_offsets(count: int, width: float) -> np.ndarray:
    return (np.arange(count, dtype=np.float64) - (count - 1) / 2.0) * width


def draw_divider(ax: Axes, x: float) -> None:
    ax.axvline(x, color=DIVIDER, linestyle="--", linewidth=0.75, zorder=1)


def format_log_tick(value: float, _pos: int) -> str:
    if value >= 1000:
        return f"{round(value):,}"
    if value >= 1:
        return f"{round(value)}"
    return f"{value:g}"


def apply_log_ticks(
    ax: Axes,
    lo: float,
    hi: float,
    ticks: Sequence[float],
    formatter: Callable[[float, int], str] = format_log_tick,
) -> None:
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    visible = [t for t in ticks if lo <= t <= hi]
    if visible:
        ax.yaxis.set_major_locator(FixedLocator(visible))
        ax.yaxis.set_major_formatter(FuncFormatter(formatter))
        ax.yaxis.set_minor_formatter(NullFormatter())


def p99_legend_handle() -> Line2D:
    return Line2D(
        [0],
        [0],
        color=INK,
        linewidth=0.85,
        marker="D",
        markersize=4.0,
        markerfacecolor="white",
        markeredgecolor=INK,
        label="p99 (bar = p50)",
    )


def finish_grid_figure(
    fig: Figure,
    title: str,
    handles: Sequence[Artist],
    out_path: Path,
    *,
    handlelength: float = 1.2,
) -> Path:
    fig.suptitle(title, y=0.985, fontsize=12.0, color=INK)
    fig.legend(
        handles=list(handles),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=len(handles),
        columnspacing=1.3,
        handlelength=handlelength,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.895), h_pad=1.6, w_pad=0.9)
    return save_svg(fig, out_path)


def save_svg(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return path


def _short_commit(commit: str) -> str:
    base = commit.removesuffix("-dirty")
    return f"{base[:8]}-dirty" if commit.endswith("-dirty") else base[:8]


def warn_mixed_commits(label: str, commits: Collection[str]) -> None:
    unique = sorted({_short_commit(commit) for commit in commits if commit})
    if len(unique) > 1:
        print(f"warning: {label} mixes results from different commits: {', '.join(unique)}")
