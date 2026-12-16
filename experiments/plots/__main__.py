# Generates SVG plots from local results/ into results/plots/.

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from experiments.baselines.vllm.plot import plot_vllm_workloads_figure, vllm_figure_available
from experiments.plots.benchmarks import plot_benchmark_figure
from experiments.plots.figures import (
    BENCHMARK_FIGURES,
    CONCURRENCY_FIGURES,
    HANDOFF_FIGURES,
    SERVING_FIGURES,
    VLLM_WORKLOAD_FIGURES,
)
from experiments.plots.handoff import plot_handoff_figure
from experiments.plots.serving import plot_concurrency_figure, plot_serving_figure

REPO = Path(__file__).resolve().parent.parent.parent

# (group name, specs, render fn, optional availability check for default runs)
FIGURE_GROUPS: tuple[
    tuple[
        str, Sequence[Any], Callable[[Any, Path, Path], Path], Callable[[Any, Path], bool] | None
    ],
    ...,
] = (
    ("benchmarks", BENCHMARK_FIGURES, plot_benchmark_figure, None),
    ("handoff", HANDOFF_FIGURES, plot_handoff_figure, None),
    ("serving", SERVING_FIGURES, plot_serving_figure, None),
    ("serving", CONCURRENCY_FIGURES, plot_concurrency_figure, None),
    ("vllm", VLLM_WORKLOAD_FIGURES, plot_vllm_workloads_figure, vllm_figure_available),
)


def all_figure_names() -> list[str]:
    return [spec.name for _, specs, _, _ in FIGURE_GROUPS for spec in specs]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.plots",
        description="Generate SVG plots from results/.",
    )
    parser.add_argument("--results", type=Path, default=REPO / "results")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="limit to 'benchmarks', 'handoff', 'serving', 'vllm', or specific figure names",
    )
    parser.add_argument("--list", action="store_true", help="list available figure names and exit")
    args = parser.parse_args(argv)

    if args.list:
        for name in all_figure_names():
            print(name)
        return

    output_dir: Path = args.out if args.out is not None else args.results / "plots"
    requested = set(args.only) if args.only is not None else None
    written: list[Path] = []
    for group, specs, render, available in FIGURE_GROUPS:
        for spec in specs:
            if requested is not None and group not in requested and spec.name not in requested:
                continue
            # Skip unpulled vLLM baselines in default `make plots`; fail loudly on explicit --only.
            if requested is None and available is not None and not available(spec, args.results):
                continue
            written.append(render(spec, args.results, output_dir))
    if not written:
        groups = dict.fromkeys(g for g, _, _, _ in FIGURE_GROUPS)
        available_names = ", ".join([*groups, *all_figure_names()])
        raise SystemExit(
            f"no figures matched {sorted(requested or ())}; choose from: {available_names}"
        )
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
