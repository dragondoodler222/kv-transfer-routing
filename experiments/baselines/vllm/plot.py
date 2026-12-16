# Renders 6-panel Resin vs. vLLM workload comparison figures (throughput, latency, and parity).

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.plots.serving import (
    ServeArm,
    ServeMetrics,
    finish_workload_panel,
    load_serve_run,
    plot_serving_panels,
)
from experiments.plots.style import (
    EDGE,
    HANDOFF_COLOR,
    MUTED,
    STAGE_COLORS,
    TARGET_COLOR,
    TRANSFER_COLOR,
    VLLM_COLOR,
    apply_style,
    bar_offsets,
    finish_grid_figure,
    p99_legend_handle,
    warn_mixed_commits,
)


class VLLMArm(StrEnum):
    RESIN = "resin"
    VLLM = "vllm"


VLLM_ARM_COLORS: dict[VLLMArm, str] = {VLLMArm.RESIN: TARGET_COLOR, VLLMArm.VLLM: VLLM_COLOR}


@dataclass(frozen=True)
class VLLMWorkloadSpec:
    label: str
    filename: str


@dataclass(frozen=True)
class VLLMWorkloadsFigure:
    name: str
    title: str
    directory: str
    workloads: tuple[VLLMWorkloadSpec, ...]
    resin_label: str = "Resin"
    vllm_label: str = "vLLM"
    divider_after: int | None = None

    def label_for(self, arm: VLLMArm) -> str:
        return self.resin_label if arm == VLLMArm.RESIN else self.vllm_label


type LoadedVLLMWorkload = tuple[VLLMWorkloadSpec, dict[VLLMArm, ServeMetrics]]


def vllm_figure_available(spec: VLLMWorkloadsFigure, results: Path) -> bool:
    resin_root = results / "bench-serve" / spec.directory
    vllm_root = results / "bench-serve-vllm" / spec.directory
    return all(
        (resin_root / w.filename).is_file() and (vllm_root / w.filename).is_file()
        for w in spec.workloads
    )


def _safe_ratio(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def _plot_parity_panel(
    ax: Axes, workloads: Sequence[LoadedVLLMWorkload], divider_after: int | None
) -> None:
    series: tuple[tuple[str, str, Callable[[ServeMetrics, ServeMetrics], float]], ...] = (
        (
            "Output tok/s",
            TRANSFER_COLOR,
            lambda r, v: _safe_ratio(r.tok_s_per_gpu, v.tok_s_per_gpu),
        ),
        ("TTFT speed", HANDOFF_COLOR, lambda r, v: _safe_ratio(v.ttft_p50_ms, r.ttft_p50_ms)),
        (
            "TPOT speed",
            STAGE_COLORS["transfer"],
            lambda r, v: _safe_ratio(v.tpot_p50_ms, r.tpot_p50_ms),
        ),
    )
    width = 0.25
    offsets = bar_offsets(len(series), width)
    ymax = 1.15
    for idx, (_, by_arm) in enumerate(workloads):
        resin, vllm = by_arm[VLLMArm.RESIN], by_arm[VLLMArm.VLLM]
        for (label, color, ratio_of), offset in zip(series, offsets, strict=True):
            ratio = ratio_of(resin, vllm)
            ymax = max(ymax, ratio)
            ax.bar(
                float(idx + offset),
                ratio,
                width=width * 0.9,
                color=color,
                edgecolor=EDGE,
                linewidth=0.55,
                label=label if idx == 0 else None,
                zorder=3,
            )
    ax.axhline(1.0, color=MUTED, linestyle="--", linewidth=0.9, zorder=2)
    finish_workload_panel(
        ax, [w.label for w, _ in workloads], "(f) Resin / vLLM Parity", "Ratio", divider_after
    )
    ax.set_ylim(0.0, ymax * 1.26)
    ax.legend(
        loc="upper center",
        ncol=3,
        fontsize=7.0,
        handlelength=0.9,
        columnspacing=0.7,
        handletextpad=0.35,
    )


def plot_vllm_workloads_figure(spec: VLLMWorkloadsFigure, results: Path, out_dir: Path) -> Path:
    apply_style()
    resin_root = results / "bench-serve" / spec.directory
    vllm_root = results / "bench-serve-vllm" / spec.directory
    loaded: list[LoadedVLLMWorkload] = []
    commits: set[str] = set()
    for w in spec.workloads:
        by_arm = {
            VLLMArm.RESIN: load_serve_run(resin_root / w.filename, ServeArm.TARGET),
            VLLMArm.VLLM: load_serve_run(vllm_root / w.filename, ServeArm.TARGET),
        }
        loaded.append((w, by_arm))
        commits.update(m.commit for m in by_arm.values())
    warn_mixed_commits(spec.name, commits)

    def ratio_label(
        row: Sequence[tuple[VLLMArm, ServeMetrics]],
        arm: VLLMArm,
        val: float,
        metric: Callable[[ServeMetrics], float],
    ) -> str | None:
        vllm_val = next((metric(m) for a, m in row if a == VLLMArm.VLLM), 0.0)
        return f"{val / vllm_val:.2f}x" if arm == VLLMArm.RESIN and vllm_val > 0 else None

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.2))
    plot_serving_panels(
        axes,
        [w.label for w, _ in loaded],
        [[(arm, by_arm[arm]) for arm in (VLLMArm.RESIN, VLLMArm.VLLM)] for _, by_arm in loaded],
        spec.divider_after,
        VLLM_ARM_COLORS.__getitem__,
        ratio_label,
        ttft_ticks=(50, 100, 300, 1000, 3000, 10000, 30000),
        tpot_ticks=(5, 10, 20, 50, 100, 200, 500),
        e2e_title="(e) End-to-End Latency",
    )
    _plot_parity_panel(axes[1, 2], loaded, spec.divider_after)
    handles: list[Patch | Line2D] = [
        Patch(
            facecolor=VLLM_ARM_COLORS[arm],
            edgecolor=EDGE,
            linewidth=0.55,
            label=spec.label_for(arm),
        )
        for arm in VLLMArm
    ]
    handles.append(p99_legend_handle())
    return finish_grid_figure(fig, spec.title, handles, out_dir / f"{spec.name}.svg")
