# The paper's routing figures for `make plots`: the serving system, each routing system's frontier
# beside the share of questions it sends to each option, and every system's frontier on one plot.
# They read results/question-routing/ (`make pull`): both per-pair results and the two-stage one.

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from experiments.plots.paper import DOWN_RECIPE, UP_RECIPE, PaperFigure

UP = f"question-routing/qwen3-4b_qwen3-32b/{UP_RECIPE}-stock-native_b200.json"
DOWN = f"question-routing/qwen3-32b_qwen3-4b/{DOWN_RECIPE}_b200.json"
FULL = f"question-routing/qwen3-4b_qwen3-32b/full-{UP_RECIPE}+{DOWN_RECIPE}_b200.json"
OPTION_STYLE = {  # label, color
    "up:stay": ("4B answers", "C7"),
    "up:handoff": ("Transfer 4B → 32B", "C1"),
    "up:recompute": ("Re-prefill on 32B", "C5"),
    "down:stay": ("32B answers", "C3"),
    "down:handoff": ("Transfer 32B → 4B", "C0"),
    "down:recompute": ("Re-prefill on 4B", "C4"),
}
COST = "GPU time (fraction of 32B alone)"
type Point = tuple[float, ...]


# One routing system's options, and its frontiers by router, with costs as shares of the 32B
# answering alone.
@dataclass(frozen=True)
class System:
    options: list[str]
    curves: dict[str, list[Point]]


# Every system, the 4B and 32B alone, and the fixed points marked on each frontier.
class Routing:
    def __init__(self, results: Path) -> None:
        up, down, full = (json.loads((results / path).read_text()) for path in (UP, DOWN, FULL))
        alone: dict[str, dict[str, float]] = full["alone"]
        self.four = (alone["up:source"]["measured"], alone["up:source"]["score"])
        self.thirty_two = (alone["up:target"]["measured"], alone["up:target"]["score"])
        fixed = dict(
            zip(
                full["mechanisms"]["full-handoff"],
                full["curves"]["full-handoff/fixed"],
                strict=True,
            )
        )
        # Per-pair costs are shares of always recomputing: up's is the 32B alone plus the 4B's
        # prefill, so dividing by the 32B alone's share rescales; down's is the 4B re-prefilling.
        scales = {
            "up": 1 / up["alone"]["qwen3-32b"]["measured"],
            "down": fixed["down:recompute"][0],
        }
        self.systems: dict[str, System] = {}
        for setup, saved in (("up", up), ("down", down)):
            options = [f"{setup}:{option}" for option in saved["mechanisms"]["handoff"]]
            points = [(c * scales[setup], s, sh) for c, s, sh in saved["curves"]["handoff/knn"]]
            self.systems[setup] = System(options, {"knn": points})
        for mechanism in ("full-handoff", "full-semi-handoff"):
            curves = {
                router: [tuple(p) for p in full["curves"][f"{mechanism}/{router}"]]
                for router in ("prompt-knn+prompt-knn", "prompt-knn+knn")
            }
            self.systems[mechanism] = System(full["mechanisms"][mechanism], curves)
        self.marks: list[tuple[str, tuple[float, float], str, str]] = [
            ("4B only", self.four, "o", "C7")
        ]
        if "qwen3-14b-32b:source" in alone:
            middle = alone["qwen3-14b-32b:source"]
            self.marks.append(("14B only", (middle["measured"], middle["score"]), "s", "C2"))
        self.marks += [
            ("32B only", self.thirty_two, "D", "C3"),
            ("Transfer 4B → 32B only", (fixed["up:handoff"][0], fixed["up:handoff"][1]), "^", "C1"),
            (
                "Transfer 32B → 4B only",
                (fixed["down:handoff"][0], fixed["down:handoff"][1]),
                "v",
                "C0",
            ),
        ]

    # A frontier from the 4B alone to the 32B alone: a router that can answer with the 4B alone
    # starts there, and past its dearest point it can send more to the 32B (a straight mix), or
    # spend nothing more if it already scores at least the 32B's. A router that always waits for
    # the 32B's prefill can't reach the 4B's cost, so it starts at its own cheapest point.
    def extended(self, points: list[Point]) -> list[tuple[float, float]]:
        kept = [(p[0], p[1]) for p in envelope(points)]
        top = self.thirty_two
        tail = top if kept[-1][1] < top[1] else (top[0], kept[-1][1])
        head = [self.four] if kept[0][0] < self.four[0] + 0.02 else []
        return head + kept + [tail]

    def frame(self, ax: Axes, title: str) -> None:
        (c4, s4), (c32, s32) = self.four, self.thirty_two
        ax.plot([c4, c32], [s4, s32], color="0.6", ls=":", lw=1.0, label="Random 4B/32B")
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0.47, 0.67)
        ax.set_xlabel(COST)
        ax.set_ylabel("Mean score (15 tasks)")
        ax.set_title(title)
        ax.grid(True, lw=0.3, alpha=0.5)

    def mark(self, ax: Axes) -> None:
        for label, (cost, score), marker, color in self.marks:
            ax.scatter(
                cost,
                score,
                marker=marker,
                s=22,
                color=color,
                edgecolor="black",
                lw=0.4,
                zorder=5,
                label=label,
            )

    def line(
        self, ax: Axes, points: list[Point], label: str, color: str, style: str, width: float
    ) -> None:
        line = self.extended(points)
        ax.plot(
            [p[0] for p in line], [p[1] for p in line], color=color, ls=style, lw=width, label=label
        )

    def pareto(self, ax: Axes, name: str, title: str) -> None:
        self.frame(ax, title)
        system = self.systems[name]
        # In a 3-option system a BGE router would decide before the fixed model's prefill, so it
        # chooses among other options: only the two-stage systems show it.
        if "prompt-knn+knn" in system.curves:
            self.line(ax, system.curves["prompt-knn+prompt-knn"], "BGE prompt kNN", "C9", "--", 1.3)
            self.line(
                ax, system.curves["prompt-knn+knn"], "BGE kNN, then KV-cache kNN", "k", "-", 1.3
            )
        else:
            self.line(ax, system.curves["knn"], "KV-cache kNN", "k", "-", 1.3)
        self.mark(ax)
        ax.legend(
            fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2
        )

    # Each option's share of questions along the final router's frontier.
    def mix(self, ax: Axes, name: str, title: str) -> None:
        system = self.systems[name]
        router = "prompt-knn+knn" if "prompt-knn+knn" in system.curves else "knn"
        kept = envelope(system.curves[router])
        costs = [p[0] for p in kept]
        shares = np.array([p[2] for p in kept]).T * 100
        order = [option for option in OPTION_STYLE if option in system.options]
        ax.stackplot(
            costs,
            [shares[system.options.index(option)] for option in order],
            colors=[OPTION_STYLE[option][1] for option in order],
            labels=[OPTION_STYLE[option][0] for option in order],
            alpha=0.85,
            lw=0,
        )
        ax.set_xlim(min(costs), max(costs))
        ax.set_ylim(0, 100)
        ax.set_xlabel(COST)
        ax.set_ylabel("Questions routed (%)")
        ax.set_title(title)
        ax.legend(
            fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2
        )


# The points no other point beats on both cost and score, by increasing cost.
def envelope(points: list[Point]) -> list[Point]:
    kept: list[Point] = []
    for point in sorted(points, key=lambda p: (p[0], -p[1])):
        if not kept or point[1] > kept[-1][1]:
            kept.append(point)
    return kept


def system_figure(name: str, title: str) -> Callable[[Path], Figure]:
    def draw(results: Path) -> Figure:
        routing = Routing(results)
        figure, (left, right) = plt.subplots(1, 2, figsize=(6.75, 3.3))
        routing.pareto(left, name, f"{title}: frontier")
        routing.mix(right, name, f"{title}: routing")
        return figure

    return draw


def every_frontier(results: Path) -> Figure:
    routing = Routing(results)
    figure, ax = plt.subplots(figsize=(3.6, 3.8))
    routing.frame(ax, "Full Pareto frontier")
    for name, router, label, color, style in [
        ("up", "knn", "3 options, 4B prefills", "C1", "-"),
        ("down", "knn", "3 options, 32B prefills", "C0", "-"),
        ("full-handoff", "prompt-knn+knn", "6 options", "C4", "-"),
        ("full-semi-handoff", "prompt-knn+prompt-knn", "4 options, BGE kNN only", "C9", "--"),
        ("full-semi-handoff", "prompt-knn+knn", "4 options (ours)", "k", "-"),
    ]:
        width = 1.6 if color == "k" else 1.1
        routing.line(ax, routing.systems[name].curves[router], label, color, style, width)
    routing.mark(ax)
    ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    return figure


def final_mix(results: Path) -> Figure:
    figure, ax = plt.subplots(figsize=(3.4, 3.1))
    Routing(results).mix(ax, "full-semi-handoff", "4 options: routing")
    return figure


# The serving system: a BGE router picks the model that prefills, which then answers, transfers
# its mapped cache to the other model, or has the other model prefill again.
def system_diagram(_: Path) -> Figure:
    figure, ax = plt.subplots(figsize=(6.75, 2.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")

    def box(
        x: float, y: float, text: str, w: float = 1.5, h: float = 0.62, fill: str = "white"
    ) -> None:
        style = "round,pad=0.02,rounding_size=0.08"
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - h / 2), w, h, boxstyle=style, fc=fill, ec="black", lw=0.9
            )
        )
        ax.text(x, y, text, ha="center", va="center", fontsize=8)

    def arrow(
        a: tuple[float, float],
        b: tuple[float, float],
        color: str = "black",
        style: str = "-",
        width: float = 1.0,
    ) -> None:
        ax.add_patch(
            FancyArrowPatch(
                a,
                b,
                arrowstyle="-|>",
                mutation_scale=9,
                color=color,
                lw=width,
                linestyle=style,
                shrinkA=0,
                shrinkB=0,
            )
        )

    top, bottom, prefill, decode = 3.25, 0.75, 4.0, 7.3
    box(0.55, 2.0, "Prompt", w=0.9)
    box(2.0, 2.0, "BGE kNN\nrouter", w=1.2, h=0.75, fill="0.93")
    box(prefill, top, "Qwen3-32B\nprefill")
    box(prefill, bottom, "Qwen3-4B\nprefill")
    box(decode, top, "Qwen3-32B\ndecode")
    box(decode, bottom, "Qwen3-4B\ndecode")
    box(9.4, 2.0, "Response", w=1.0)
    arrow((1.0, 2.0), (1.4, 2.0))
    arrow((2.6, 2.15), (prefill - 0.75, top - 0.1))
    arrow((2.6, 1.85), (prefill - 0.75, bottom + 0.1))
    arrow((decode + 0.75, top - 0.1), (8.9, 2.15))
    arrow((decode + 0.75, bottom + 0.1), (8.9, 1.85))
    stay, transfer, again = "0.35", "C0", "C1"
    middle = (prefill + decode) / 2
    # Stay: the prefilling model decodes its own cache.
    arrow((prefill + 0.75, top), (decode - 0.75, top), stay)
    arrow((prefill + 0.75, bottom), (decode - 0.75, bottom), stay)
    ax.text(middle, top + 0.08, "stay", ha="center", va="bottom", color=stay, fontsize=7.5)
    ax.text(middle, bottom - 0.08, "stay", ha="center", va="top", color=stay, fontsize=7.5)
    # Transfer: the KV cache is mapped across and the other model decodes.
    arrow((prefill + 0.75, top - 0.2), (decode - 0.75, bottom + 0.2), transfer, width=1.2)
    arrow((prefill + 0.75, bottom + 0.2), (decode - 0.75, top - 0.2), transfer, width=1.2)
    label = "transfer\n(mapped KV)"
    ax.text(middle + 0.55, 2.0, label, ha="left", va="center", color=transfer, fontsize=7.5)
    # Re-prefill: the other model prefills the prompt again from scratch.
    arrow((prefill - 0.15, top - 0.31), (prefill - 0.15, bottom + 0.31), again, "--")
    arrow((prefill + 0.15, bottom + 0.31), (prefill + 0.15, top - 0.31), again, "--")
    ax.text(prefill - 0.3, 2.0, "re-prefill", ha="right", va="center", color=again, fontsize=7.5)
    return figure


ROUTED = (UP, DOWN, FULL)
PAPER_FIGURES = {
    figure.name: figure
    for figure in (
        PaperFigure("paper_system", (), system_diagram, pad=0.2),
        PaperFigure("paper_routing_up", ROUTED, system_figure("up", "3 options: 4B prefills")),
        PaperFigure("paper_routing_down", ROUTED, system_figure("down", "3 options: 32B prefills")),
        PaperFigure("paper_routing_six", ROUTED, system_figure("full-handoff", "6 options")),
        PaperFigure("paper_routing_frontiers", ROUTED, every_frontier),
        PaperFigure("paper_routing_final_mix", ROUTED, final_mix),
    )
}
