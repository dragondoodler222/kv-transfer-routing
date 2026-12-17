import json
from pathlib import Path

from experiments.plots.paper import plot_paper_figure
from experiments.question_routing.plots import DOWN, FULL, PAPER_FIGURES, UP, Routing, envelope


def _write(results: Path) -> None:
    curve = [
        [0.3, 0.55, [0.5, 0.3, 0.2]],
        [0.2, 0.52, [1.0, 0.0, 0.0]],
        [0.5, 0.6, [0.2, 0.4, 0.4]],
    ]
    for path, scale in ((UP, 1.2), (DOWN, 1.0)):
        saved = {
            "mechanisms": {"handoff": ["stay", "handoff", "recompute"]},
            "curves": {"handoff/knn": curve},
            "alone": {"qwen3-32b": {"score": 0.65, "measured": 1 / scale}},
        }
        (results / path).parent.mkdir(parents=True, exist_ok=True)
        (results / path).write_text(json.dumps(saved))
    six = [
        f"{setup}:{option}"
        for setup in ("up", "down")
        for option in ("stay", "handoff", "recompute")
    ]
    four = [f"{setup}:{option}" for setup in ("up", "down") for option in ("stay", "handoff")]
    routed = [[0.19, 0.52, [1.0, 0, 0, 0]], [0.4, 0.63, [0.4, 0.4, 0.1, 0.1]]]
    full = {
        "mechanisms": {"full-handoff": six, "full-semi-handoff": four},
        "curves": {
            "full-handoff/fixed": [
                [0.19, 0.52],
                [0.35, 0.56],
                [1.16, 0.65],
                [0.96, 0.65],
                [0.95, 0.51],
                [1.09, 0.53],
            ],
            "full-handoff/prompt-knn+prompt-knn": [[*p[:2], [*p[2], 0, 0]] for p in routed],
            "full-handoff/prompt-knn+knn": [[*p[:2], [*p[2], 0, 0]] for p in routed],
            "full-semi-handoff/prompt-knn+prompt-knn": routed,
            "full-semi-handoff/prompt-knn+knn": routed,
        },
        "alone": {
            "up:source": {"score": 0.52, "measured": 0.19},
            "up:target": {"score": 0.65, "measured": 1.0},
            "qwen3-14b-32b:source": {"score": 0.61, "measured": 0.42},
        },
    }
    (results / FULL).write_text(json.dumps(full))


# Per-pair costs are rescaled to shares of the 32B alone, and each frontier is a Pareto envelope.
def test_routing_rescales_per_pair_costs_and_renders(tmp_path: Path) -> None:
    _write(tmp_path)
    routing = Routing(tmp_path)
    assert routing.systems["up"].curves["knn"][0][0] == 0.3 * 1.2
    assert routing.systems["down"].curves["knn"][0][0] == 0.3 * 1.09
    assert [p[:2] for p in envelope(routing.systems["up"].curves["knn"])] == [
        (0.2 * 1.2, 0.52),
        (0.3 * 1.2, 0.55),
        (0.5 * 1.2, 0.6),
    ]
    assert "14B only" in [label for label, *_ in routing.marks]
    for figure in PAPER_FIGURES.values():
        assert plot_paper_figure(figure, tmp_path, tmp_path / "figs").exists()
