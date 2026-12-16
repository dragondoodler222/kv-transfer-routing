# Renders 6-panel serving workload and concurrency-scaling SVG figures with TTFT stage breakdowns.

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import msgspec
import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

from experiments.plots.style import (
    DISAGG_COLOR,
    EDGE,
    INK,
    SOURCE_COLOR,
    STAGE_COLORS,
    TARGET_COLOR,
    TRANSFER_COLOR,
    apply_log_ticks,
    apply_style,
    bar_offsets,
    draw_divider,
    finish_grid_figure,
    p99_legend_handle,
    warn_mixed_commits,
)


class ServeArm(StrEnum):
    SOURCE = "source"
    TARGET = "target"
    TRANSFER_LIVE = "transfer_live"
    TRANSFER_DISAGG = "transfer_disagg"


SERVE_ARM_COLORS: dict[ServeArm, str] = {
    ServeArm.SOURCE: SOURCE_COLOR,
    ServeArm.TARGET: TARGET_COLOR,
    ServeArm.TRANSFER_LIVE: TRANSFER_COLOR,
    ServeArm.TRANSFER_DISAGG: DISAGG_COLOR,
}
SERVE_ARM_LABELS: dict[ServeArm, str] = {
    ServeArm.SOURCE: "Source",
    ServeArm.TARGET: "Target",
    ServeArm.TRANSFER_LIVE: "Transfer (live, 8 GPUs)",
    ServeArm.TRANSFER_DISAGG: "Transfer (disagg, 8 GPUs)",
}
TRANSFER_ARMS = frozenset({ServeArm.TRANSFER_LIVE, ServeArm.TRANSFER_DISAGG})
_ARM_MARKERS: dict[ServeArm, str] = {
    ServeArm.SOURCE: "s",
    ServeArm.TARGET: "o",
    ServeArm.TRANSFER_LIVE: "D",
    ServeArm.TRANSFER_DISAGG: "v",
}


# The solid p50 line an arm draws in line panels and legends.
def _median_line(arm: ServeArm, markersize: float = 5.2) -> dict[str, Any]:
    return {
        "color": SERVE_ARM_COLORS[arm],
        "linestyle": "-",
        "marker": _ARM_MARKERS[arm],
        "markersize": markersize,
        "markeredgecolor": EDGE,
        "markeredgewidth": 0.6,
        "linewidth": 1.8,
    }


# Saved results per arm, drawn in ServeArm order.
def _arm_runs(files: Mapping[ServeArm, str]) -> list[tuple[ServeArm, str]]:
    return [(arm, files[arm]) for arm in ServeArm if arm in files]


@dataclass(frozen=True)
class WorkloadSpec:
    label: str
    files: Mapping[ServeArm, str]

    def runs(self) -> list[tuple[ServeArm, str]]:
        return _arm_runs(self.files)


# Arms keep their default labels unless `labels` names them.
@dataclass(frozen=True)
class ServingFigure:
    name: str
    title: str
    directory: str
    workloads: tuple[WorkloadSpec, ...]
    labels: Mapping[ServeArm, str] = field(default_factory=dict[ServeArm, str])
    stage_arm: ServeArm | None = None
    stage_title: str | None = None
    divider_after: int | None = None

    def label_for(self, arm: ServeArm) -> str:
        return self.labels.get(arm, SERVE_ARM_LABELS[arm])


@dataclass(frozen=True)
class ConcurrencyPoint:
    concurrency: int
    files: Mapping[ServeArm, str]

    def runs(self) -> list[tuple[ServeArm, str]]:
        return _arm_runs(self.files)


@dataclass(frozen=True)
class ConcurrencyFigure:
    name: str
    title: str
    directory: str
    points: tuple[ConcurrencyPoint, ...]
    labels: Mapping[ServeArm, str] = field(default_factory=dict[ServeArm, str])

    def label_for(self, arm: ServeArm) -> str:
        return self.labels.get(arm, SERVE_ARM_LABELS[arm])


@dataclass(frozen=True)
class StageBreakdown:
    export_ms: float
    queue_ms: float
    transfer_ms: float
    map_ms: float
    first_token_ms: float
    ttft_mean_ms: float
    colocated: bool = False


@dataclass(frozen=True)
class ServeMetrics:
    arm: ServeArm
    commit: str
    effective_gpus: int
    tok_s_per_gpu: float
    in_ktok_s_per_gpu: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p99_ms: float
    e2e_p50_s: float
    e2e_p99_s: float
    stages: StageBreakdown | None


type LoadedWorkload = tuple[WorkloadSpec, list[ServeMetrics]]


def effective_gpus(data: dict[str, Any], route: str) -> int:
    return int(data["summary"]["routes"][route]["gpus"])


def compute_stages(done_requests: Sequence[dict[str, Any]]) -> StageBreakdown | None:
    reqs = [
        r
        for r in done_requests
        if {"exported", "fetched", "mapped"} <= set(r.get("stages", {}))
        and r.get("transfer") is not None
    ]
    if not reqs:
        return None
    cols: list[list[float]] = [[] for _ in range(6)]
    for r in reqs:
        sent = float(r["sent"])
        st = r["stages"]
        exported, fetched, mapped = float(st["exported"]), float(st["fetched"]), float(st["mapped"])
        first_tok, xfer_s = float(r["token_times"][0]), float(r["transfer"]["seconds"])
        vals = (
            (exported - sent) * 1000.0,
            max(0.0, (fetched - exported) - xfer_s) * 1000.0,
            xfer_s * 1000.0,
            (mapped - fetched) * 1000.0,
            (first_tok - mapped) * 1000.0,
            (first_tok - sent) * 1000.0,
        )
        for col, v in zip(cols, vals, strict=True):
            col.append(v)
    means = [float(np.mean(c)) for c in cols]
    return StageBreakdown(means[0], means[1], means[2], means[3], means[4], means[5])


def compute_colocated_stages(data: dict[str, Any], ttft_mean_ms: float) -> StageBreakdown | None:
    workers = data.get("workers")
    if not isinstance(workers, dict) or not workers:
        return None
    src_sum = tgt_sum = 0.0
    src_n = tgt_n = 0
    for worker in workers.values():
        metrics = worker.get("metrics") if isinstance(worker, dict) else None
        if not isinstance(metrics, dict) or "source" not in metrics or "target" not in metrics:
            return None
        sr, tr = metrics["source"].get("requests", {}), metrics["target"].get("requests", {})
        s_ttft, t_ttft = (
            sr.get("time_to_first_token_seconds", {}),
            tr.get("time_to_first_token_seconds", {}),
        )
        sn, tn = int(sr.get("completed_requests", 0)), int(tr.get("completed_requests", 0))
        if sn <= 0 or tn <= 0 or "sum" not in s_ttft or "sum" not in t_ttft:
            return None
        src_n += sn
        tgt_n += tn
        src_sum += float(s_ttft["sum"])
        tgt_sum += float(t_ttft["sum"])
    src_ms, tgt_ms = (src_sum / src_n) * 1000.0, (tgt_sum / tgt_n) * 1000.0
    if ttft_mean_ms <= 0.0 or src_ms < 0.0 or tgt_ms < 0.0:
        return None
    parts = src_ms + tgt_ms
    if parts > ttft_mean_ms:
        scale = ttft_mean_ms / parts
        src_ms, tgt_ms, queue_ms = src_ms * scale, tgt_ms * scale, 0.0
    else:
        queue_ms = max(0.0, ttft_mean_ms - parts)
    return StageBreakdown(src_ms, queue_ms, 0.0, tgt_ms, 0.0, ttft_mean_ms, colocated=True)


def load_serve_run(path: Path, arm: ServeArm) -> ServeMetrics:
    if not path.is_file():
        raise FileNotFoundError(f"missing bench-serve json: {path}")
    data = msgspec.json.decode(path.read_bytes())
    commit = str(data.get("commit") or "").strip()
    if not commit:
        raise ValueError(f"{path} is missing commit metadata")
    routes = data["summary"]["routes"]
    if len(routes) != 1:
        raise ValueError(f"{path} has {len(routes)} routes ({sorted(routes)}); expected 1")
    route, summary = next(iter(routes.items()))
    if int(summary.get("rejected", 0)) > 0:
        print(f"warning: {path} had {summary['rejected']} rejected requests")
    # Replay runs stand in for an external source and count GPUs differently.
    cluster = data.get("cluster", {})
    route_cfg = cluster.get("routes", {}).get(route, {})
    used_pools = {route_cfg.get("prefill"), route_cfg.get("decode")} - {None}
    pools = cluster.get("pools", {})
    if data.get("workload", {}).get("replay") or any(
        pools.get(name, {}).get("replay") for name in used_pools
    ):
        raise ValueError(f"{path} is a replay run, which these figures don't plot")
    gpus = effective_gpus(data, route)
    done = [
        r
        for r in data.get("requests", [])
        if r.get("token_times") and r.get("done") is not None and r.get("error") is None
    ]
    input_tokens = sum(int(r["prompt_tokens"]) for r in done if r.get("prompt_tokens") is not None)
    wall = float(summary["wall_seconds"])
    if wall <= 0.0:
        raise ValueError(f"{path} has non-positive wall_seconds={wall}")
    if "prefill_exported" in summary:
        stages = compute_stages(done)
    elif arm in TRANSFER_ARMS:
        stages = compute_colocated_stages(data, float(summary["ttft"]["mean"]) * 1000.0)
    else:
        stages = None
    return ServeMetrics(
        arm=arm,
        commit=commit,
        effective_gpus=gpus,
        tok_s_per_gpu=float(summary["output_tokens_per_second"]) / gpus,
        in_ktok_s_per_gpu=(input_tokens / wall / gpus) / 1000.0,
        ttft_p50_ms=float(summary["ttft"]["p50"]) * 1000.0,
        ttft_p99_ms=float(summary["ttft"]["p99"]) * 1000.0,
        tpot_p50_ms=float(summary["tpot"]["p50"]) * 1000.0,
        tpot_p99_ms=float(summary["tpot"]["p99"]) * 1000.0,
        e2e_p50_s=float(summary["e2e"]["p50"]),
        e2e_p99_s=float(summary["e2e"]["p99"]),
        stages=stages,
    )


def finish_workload_panel(
    ax: Axes, labels: Sequence[str], title: str, ylabel: str, divider_after: int | None
) -> None:
    if divider_after is not None:
        draw_divider(ax, divider_after + 0.5)
    ax.set_title(title, pad=6)
    ax.set_ylabel(ylabel)
    ax.set_xticks(np.arange(len(labels), dtype=np.float64))
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_xlim(-0.5, len(labels) - 0.5)


def draw_styled_bar(ax: Axes, x: float, height: float, width: float, color: str) -> None:
    ax.bar(x, height, width=width * 0.92, color=color, edgecolor=EDGE, linewidth=0.55, zorder=3)


def plot_serving_panels[T](
    axes: Any,
    labels: Sequence[str],
    entries: Sequence[Sequence[tuple[T, ServeMetrics]]],
    divider_after: int | None,
    color_of: Callable[[T], str],
    ratio_label: Callable[
        [Sequence[tuple[T, ServeMetrics]], T, float, Callable[[ServeMetrics], float]], str | None
    ],
    *,
    ratio_fontsize: float = 8.1,
    ttft_ticks: tuple[float, ...] = (100, 300, 1000, 3000, 10000, 30000),
    tpot_ticks: tuple[float, ...] = (10, 20, 50, 100, 200, 500),
    e2e_title: str = "(e) Latency",
) -> None:
    max_arms = max((len(row) for row in entries), default=3)
    width = 0.36 if max_arms <= 2 else 0.27

    for ax, metric, title, ylabel in (
        (axes[0, 0], lambda m: m.tok_s_per_gpu, "(a) Output Throughput", "Tokens / s / GPU"),
        (axes[0, 1], lambda m: m.in_ktok_s_per_gpu, "(b) Input Throughput", "k tokens / s / GPU"),
    ):
        ymax = max((metric(m) for row in entries for _, m in row), default=0.0)
        for idx, row in enumerate(entries):
            for (tag, m), offset in zip(row, bar_offsets(len(row), width), strict=True):
                x, val = float(idx + offset), metric(m)
                draw_styled_bar(ax, x, val, width, color_of(tag))
                text = ratio_label(row, tag, val, metric)
                if text is not None:
                    ax.text(
                        x,
                        val + ymax * 0.015,
                        text,
                        ha="center",
                        va="bottom",
                        fontsize=ratio_fontsize,
                        color=INK,
                        zorder=5,
                    )
        finish_workload_panel(ax, labels, title, ylabel, divider_after)
        ax.set_ylim(0.0, ymax * 1.18)

    for ax, p50_of, p99_of, title, ylabel, ticks in (
        (
            axes[0, 2],
            lambda m: m.ttft_p50_ms,
            lambda m: m.ttft_p99_ms,
            "(c) Time to First Token",
            "TTFT (ms)",
            ttft_ticks,
        ),
        (
            axes[1, 0],
            lambda m: m.tpot_p50_ms,
            lambda m: m.tpot_p99_ms,
            "(d) Time per Output Token",
            "TPOT (ms)",
            tpot_ticks,
        ),
        (
            axes[1, 1],
            lambda m: m.e2e_p50_s,
            lambda m: m.e2e_p99_s,
            e2e_title,
            "Latency (s)",
            (1, 2, 5, 10, 20, 50),
        ),
    ):
        ymin, ymax = float("inf"), 0.0
        for idx, row in enumerate(entries):
            for (tag, m), offset in zip(row, bar_offsets(len(row), width), strict=True):
                x, p50, p99 = float(idx + offset), p50_of(m), p99_of(m)
                ymin, ymax = min(ymin, p50), max(ymax, p99)
                draw_styled_bar(ax, x, p50, width, color_of(tag))
                ax.plot([x, x], [p50, p99], color=INK, linewidth=1.0, zorder=4)
                ax.scatter(
                    [x],
                    [p99],
                    marker="D",
                    s=20,
                    facecolor="white",
                    edgecolor=INK,
                    linewidth=0.95,
                    zorder=5,
                )
        finish_workload_panel(ax, labels, title, ylabel, divider_after)
        apply_log_ticks(ax, ymin * 0.5, ymax * 2.0, ticks)


def _stage_tag(arm: ServeArm, has_disagg: bool) -> str:
    if arm == ServeArm.TRANSFER_DISAGG:
        return "disagg"
    return "coloc" if has_disagg else "live"


def _plot_stage_panel(
    ax: Axes,
    workloads: Sequence[LoadedWorkload],
    stage_arm: ServeArm | None = None,
    title: str | None = None,
) -> None:
    entries: list[tuple[str, StageBreakdown]] = []
    for workload, arm_metrics in workloads:
        staged = [
            (m, m.stages)
            for m in arm_metrics
            if m.stages is not None and (stage_arm is None or m.arm == stage_arm)
        ]
        has_disagg = any(m.arm == ServeArm.TRANSFER_DISAGG for m, _ in staged)
        for m, stages in staged:
            label = workload.label
            if len(staged) > 1:
                compact = label.replace(" in\n", "/").replace(" out", "")
                label = f"{compact}\n({_stage_tag(m.arm, has_disagg)})"
            entries.append((label, stages))
    if not entries:
        ax.axis("off")
        return

    centers = np.arange(len(entries), dtype=np.float64)
    if all(st.colocated for _, st in entries):
        stage_layers: tuple[tuple[Callable[[StageBreakdown], float], str, str], ...] = (
            (lambda st: st.export_ms, "export", "Source prefill"),
            (lambda st: st.queue_ms, "queue", "Queue / handoff"),
            (lambda st: st.map_ms, "map", "Map + suffix + 1st tok"),
        )
    else:
        stage_layers = (
            (lambda st: st.export_ms, "export", "Export / prefill"),
            (lambda st: st.queue_ms, "queue", "Fetch queue"),
            (lambda st: st.transfer_ms, "transfer", "NIXL transfer"),
            (lambda st: st.map_ms, "map", "Map + suffix"),
            (lambda st: st.first_token_ms, "first_token", "First token"),
        )
    bottoms = np.zeros(len(entries), dtype=np.float64)
    bar_width = 0.56 if len(entries) <= 6 else 0.66
    for value_of, color_key, label in stage_layers:
        vals = np.array([value_of(st) for _, st in entries], dtype=np.float64)
        ax.bar(
            centers,
            vals,
            bottom=bottoms,
            width=bar_width,
            color=STAGE_COLORS[color_key],
            edgecolor=EDGE,
            linewidth=0.55,
            label=label,
            zorder=3,
        )
        bottoms += vals

    ymax = float(bottoms.max()) if len(bottoms) else 1.0
    label_size = 8.3 if len(entries) <= 6 else 7.2
    for idx, (_, st) in enumerate(entries):
        ax.text(
            float(centers[idx]),
            float(bottoms[idx]) + ymax * 0.025,
            f"{st.ttft_mean_ms:.0f}" if len(entries) > 6 else f"{st.ttft_mean_ms:.0f} ms",
            ha="center",
            va="bottom",
            fontsize=label_size,
            color=INK,
        )
    ax.set_title(title or "(f) Transfer TTFT Breakdown", pad=6)
    ax.set_ylabel("Mean TTFT (ms)")
    ax.set_xticks(centers)
    ax.set_xticklabels([label for label, _ in entries], fontsize=8.4 if len(entries) <= 6 else 7.1)
    ax.set_xlim(-0.5, len(entries) - 0.5)
    ax.set_ylim(0.0, ymax * 1.28)
    ax.legend(loc="upper left", fontsize=7.8, handlelength=1.0, labelspacing=0.22)


def plot_serving_figure(spec: ServingFigure, results: Path, out_dir: Path) -> Path:
    apply_style()
    root = results / "bench-serve" / spec.directory
    loaded: list[LoadedWorkload] = []
    present_arms: set[ServeArm] = set()
    commits: set[str] = set()
    for w in spec.workloads:
        metrics = [load_serve_run(root / fn, arm) for arm, fn in w.runs()]
        present_arms.update(m.arm for m in metrics)
        commits.update(m.commit for m in metrics)
        loaded.append((w, metrics))
    warn_mixed_commits(spec.name, commits)

    max_transfer = max(
        (sum(1 for m in ms if m.arm in TRANSFER_ARMS) for _, ms in loaded), default=1
    )

    def ratio_label(
        row: Sequence[tuple[ServeArm, ServeMetrics]],
        arm: ServeArm,
        val: float,
        metric: Callable[[ServeMetrics], float],
    ) -> str | None:
        target_val = next((metric(m) for a, m in row if a == ServeArm.TARGET), None)
        if arm not in TRANSFER_ARMS or not target_val or target_val <= 0:
            return None
        ratio = val / target_val
        return f"{ratio:.1f}x" if max_transfer > 1 or ratio >= 2.0 else f"{ratio:.2f}x"

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.2))
    plot_serving_panels(
        axes,
        [w.label for w, _ in loaded],
        [[(m.arm, m) for m in ms] for _, ms in loaded],
        spec.divider_after,
        SERVE_ARM_COLORS.__getitem__,
        ratio_label,
        ratio_fontsize=7.0 if max_transfer > 1 else 8.3,
    )
    _plot_stage_panel(axes[1, 2], loaded, stage_arm=spec.stage_arm, title=spec.stage_title)

    handles: list[Patch | Line2D] = [
        Patch(
            facecolor=SERVE_ARM_COLORS[arm],
            edgecolor=EDGE,
            linewidth=0.55,
            label=spec.label_for(arm),
        )
        for arm in ServeArm
        if arm in present_arms
    ]
    handles.append(p99_legend_handle())
    return finish_grid_figure(fig, spec.title, handles, out_dir / f"{spec.name}.svg")


def _plot_scaling_series(
    ax: Axes,
    concurrencies: list[int],
    by_arm: dict[ServeArm, list[tuple[int, ServeMetrics]]],
    value_of: Callable[[ServeMetrics], float],
    title: str,
    ylabel: str,
    *,
    p99_of: Callable[[ServeMetrics], float] | None = None,
    ticks: tuple[float, ...] = (),
) -> None:
    ymin, ymax = float("inf"), 0.0
    for arm in ServeArm:
        series = by_arm.get(arm)
        if not series:
            continue
        xs, ys = [c for c, _ in series], [value_of(m) for _, m in series]
        color = SERVE_ARM_COLORS[arm]
        ax.plot(xs, ys, **_median_line(arm), zorder=4)
        ymin, ymax = min(ymin, min(ys)), max(ymax, max(ys))
        if p99_of is not None:
            p99s = [p99_of(m) for _, m in series]
            ax.plot(
                xs,
                p99s,
                color=color,
                linestyle=":",
                marker=_ARM_MARKERS[arm],
                markersize=3.6,
                markerfacecolor="white",
                markeredgecolor=color,
                markeredgewidth=0.85,
                linewidth=1.1,
                alpha=0.9,
                zorder=3,
            )
            ymax = max(ymax, max(p99s))
    ax.set_xscale("log", base=2)
    ax.set_xticks(concurrencies)
    ax.set_xticklabels([str(c) for c in concurrencies], fontsize=8.8)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Concurrency")
    ax.set_title(title, pad=6)
    ax.set_ylabel(ylabel)
    if ticks and ymin < float("inf"):
        apply_log_ticks(ax, ymin * 0.55, ymax * 1.8, ticks)
    elif ymax > 0:
        ax.set_ylim(0.0, ymax * 1.15)


def _plot_frontier_panel(ax: Axes, by_arm: dict[ServeArm, list[tuple[int, ServeMetrics]]]) -> None:
    ymax = 0.0
    for arm in ServeArm:
        series = by_arm.get(arm)
        if not series:
            continue
        xs, ys = [m.tpot_p50_ms for _, m in series], [m.tok_s_per_gpu for _, m in series]
        ax.plot(xs, ys, **_median_line(arm), zorder=4)
        ymax = max(ymax, max(ys))
        for idx in (0, len(series) - 1):
            c, m = series[idx]
            ax.annotate(
                f"c={c}",
                (m.tpot_p50_ms, m.tok_s_per_gpu),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7.6,
                color=INK,
            )
    ax.set_title("(d) Throughput vs. TPOT", pad=6)
    ax.set_xlabel("TPOT p50 (ms)")
    ax.set_ylabel("Tokens / s / GPU")
    if ymax > 0:
        ax.set_ylim(0.0, ymax * 1.18)


def plot_concurrency_figure(spec: ConcurrencyFigure, results: Path, out_dir: Path) -> Path:
    apply_style()
    root = results / "bench-serve" / spec.directory
    by_arm: dict[ServeArm, list[tuple[int, ServeMetrics]]] = {}
    stage_workloads: list[LoadedWorkload] = []
    present_arms: set[ServeArm] = set()
    commits: set[str] = set()
    concurrencies = [pt.concurrency for pt in spec.points]
    for pt in spec.points:
        metrics: list[ServeMetrics] = []
        for arm, fn in pt.runs():
            m = load_serve_run(root / fn, arm)
            by_arm.setdefault(arm, []).append((pt.concurrency, m))
            metrics.append(m)
            present_arms.add(arm)
            commits.add(m.commit)
        stage_workloads.append((WorkloadSpec(f"c={pt.concurrency}", {}), metrics))
    warn_mixed_commits(spec.name, commits)

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.2))
    panels: tuple[
        tuple[
            Axes,
            Callable[[ServeMetrics], float],
            str,
            str,
            Callable[[ServeMetrics], float] | None,
            tuple[float, ...],
        ],
        ...,
    ] = (
        (
            axes[0, 0],
            lambda m: m.tok_s_per_gpu,
            "(a) Output Throughput",
            "Tokens / s / GPU",
            None,
            (),
        ),
        (
            axes[0, 1],
            lambda m: m.ttft_p50_ms,
            "(b) Time to First Token",
            "TTFT (ms)",
            lambda m: m.ttft_p99_ms,
            (50, 100, 300, 1000, 3000, 10000, 30000),
        ),
        (
            axes[0, 2],
            lambda m: m.tpot_p50_ms,
            "(c) Time per Output Token",
            "TPOT (ms)",
            lambda m: m.tpot_p99_ms,
            (5, 10, 20, 50, 100, 200, 500),
        ),
        (
            axes[1, 1],
            lambda m: m.e2e_p50_s,
            "(e) End-to-End Latency",
            "Latency (s)",
            lambda m: m.e2e_p99_s,
            (1, 2, 5, 10, 20, 50),
        ),
    )
    for ax, value_of, title, ylabel, p99_of, ticks in panels:
        _plot_scaling_series(
            ax, concurrencies, by_arm, value_of, title, ylabel, p99_of=p99_of, ticks=ticks
        )
    _plot_frontier_panel(axes[1, 0], by_arm)
    _plot_stage_panel(axes[1, 2], stage_workloads)

    handles = [
        Line2D([0], [0], **_median_line(arm, markersize=5.0), label=spec.label_for(arm))
        for arm in ServeArm
        if arm in present_arms
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            color=INK,
            linestyle=":",
            marker="o",
            markersize=3.6,
            markerfacecolor="white",
            markeredgecolor=INK,
            linewidth=1.1,
            label="p99 (solid = p50)",
        )
    )
    return finish_grid_figure(
        fig, spec.title, handles, out_dir / f"{spec.name}.svg", handlelength=1.6
    )
