# Two-stage routing across both directions of a pair of models (by default Qwen3-4B and
# Qwen3-32B), on the questions both directions answered. A question first takes a branch, the model
# that prefills its transferable prompt: "up" the up pair's source (the 4B), "down" the down pair's
# source (the 32B). It then takes one of that pair's options (frontiers.OPTIONS), with handoff as
# the mapped option (a plain transfer where a task has no handoff): mechanism "full-handoff" offers
# stay, handoff and recompute, "full-semi-handoff" all but recompute, so no question is prefilled
# twice. A question's cost under a branch and option is the branch's prefill of the
# transferable prompt plus the option's own cost, which each pair's late costs already count.
# Costs are shares of the up pair's target (the 32B) answering every question alone, with no
# source prefill, so both branches share one unit.
# One penalty, swept as in frontiers, prices both stages. Before any prefill, a question takes the
# branch whose best option has the most prompt-knn utility, predicted for every option of both
# branches, less the penalty times its expected cost. After that branch's prefill, "prompt-knn+knn"
# takes the option with the most knn utility (read from that branch's source cache) less the same,
# and "prompt-knn+prompt-knn" commits to a branch and option at once, before any prefill: its late
# stage reads the early utilities, so it takes the best of every branch's options. Bench-serve has
# no prompt encoder, so measured costs leave it out.
# Beside the four models alone (as "<setup>:<route>"), "alone" prices each --alone-pairs pair's
# source answering the same questions alone (as "<pair>:source"), for reference.
#
#   python -m experiments.question_routing.full

import argparse

import numpy as np
import polars as pl
from jaxtyping import Float

from experiments.config import RESULTS, load_pair
from experiments.context import Context
from experiments.question_routing.frontiers import (
    BUDGETS,
    OPTIONS,
    add_options,
    alone_totals,
    columns,
    default_cluster,
    macro_score,
    measured_costs,
    option_costs,
    question_table,
    router_features,
    router_utilities,
    with_embeddings,
)
from experiments.question_routing.routers import Point, at_budgets, envelope, sweep_two_stage
from kvrelay.routes import Route

SETUPS = ("up", "down")
MECHANISMS = {
    "full-handoff": ("stay", "handoff", "recompute"),
    "full-semi-handoff": ("stay", "handoff"),
}
ROUTER_PAIRS = [("prompt-knn", "prompt-knn"), ("prompt-knn", "knn")]
COST_UNIT = "the up pair's target answering every question alone, with no source prefill"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Two-stage routing across both directions")
    parser.add_argument("--up-pair", default="qwen3-4b-32b")
    parser.add_argument("--up-mapper", default="recolor-kl-d3-src-full-qh")
    parser.add_argument("--down-pair", default="qwen3-32b-4b")
    parser.add_argument("--down-mapper", default="recolor-kl-d3-tgt-attn-qh-native")
    parser.add_argument("--alone-pairs", nargs="*", default=["qwen3-14b-32b"])
    add_options(parser)
    args = parser.parse_args(argv)
    contexts = {
        "up": Context(load_pair(args.up_pair), args.up_mapper, args.replace),
        "down": Context(load_pair(args.down_pair), args.down_mapper, args.replace),
    }
    up, down = contexts["up"].pair, contexts["down"].pair
    if (up.source, up.target) != (down.target, down.source):
        raise SystemExit(f"{down.name} must pair {up.name}'s models the other way round")
    clusters = {setup: args.cluster or default_cluster(c) for setup, c in contexts.items()}
    tables = shared_questions(
        {setup: question_table(c, args.trained_native) for setup, c in contexts.items()}
    )
    utilities: dict[str, dict[str, Float[np.ndarray, "question option"]]] = {}
    embedded: list[str] = []
    for setup, context in contexts.items():
        tables[setup], name = with_embeddings(context, tables[setup])
        embedded.append(name)
        utilities[setup] = router_utilities(tables[setup], router_features(context, tables[setup]))
    alone: dict[str, dict[str, float]] = {}
    for setup, context in contexts.items():
        for route in (Route.SOURCE, Route.TARGET):
            alone[f"{setup}:{route}"] = alone_totals(
                context, route, tables[setup], args.trained_native, clusters[setup]
            )
    for pair in args.alone_pairs:
        # Only the pair's stock natives are read, so the up recipe serves as any recipe would.
        other = Context(load_pair(pair), args.up_mapper, args.replace)
        alone[f"{pair}:source"] = alone_totals(
            other, Route.SOURCE, tables["up"], False, args.cluster or default_cluster(other)
        )
    unit = alone["up:target"]["measured"]
    for totals in alone.values():
        totals["measured"] /= unit
    print("alone", alone, flush=True)
    benchmark = tables["up"]["task"].to_numpy()
    curves: dict[str, list[Point] | list[tuple[float, float]]] = {}
    reached: dict[str, list[float]] = {}
    paid = {
        setup: measured_costs(context, tables[setup], clusters[setup])
        for setup, context in contexts.items()
    }
    for mechanism, options in MECHANISMS.items():
        picked = [OPTIONS.index(option) for option in options]
        score = branches({setup: columns(tables[setup], "score", options) for setup in SETUPS})
        expected: dict[str, Float[np.ndarray, "question option"]] = {}
        actual: dict[str, Float[np.ndarray, "question option"]] = {}
        for setup in SETUPS:
            expected[setup], actual[setup] = option_costs(paid[setup], options)
        planned, spent = branches(expected), branches(actual)
        fixed: list[tuple[float, float]] = []
        for branch in range(len(SETUPS)):
            for option in range(len(options)):
                cost = float(spent[:, branch, option].sum() / unit)
                fixed.append((cost, macro_score(score[:, branch, option], benchmark)))
        curves[f"{mechanism}/fixed"] = fixed
        for early, late in ROUTER_PAIRS:
            early_utility = branches({s: utilities[s][early][:, picked] for s in SETUPS})
            late_utility = branches({s: utilities[s][late][:, picked] for s in SETUPS})
            points = sweep_two_stage(
                early_utility, late_utility, planned, spent, score, benchmark, (unit, unit)
            )
            frontier = envelope(points)
            router = f"{early}+{late}"
            curves[f"{mechanism}/{router}"] = frontier
            reached[f"{mechanism}/{router}"] = at_budgets(frontier, BUDGETS)
            print(
                mechanism,
                router,
                [round(s, 3) for s in reached[f"{mechanism}/{router}"]],
                flush=True,
            )
    first = contexts["up"]
    mappers = "+".join(contexts[setup].recipe.name for setup in SETUPS)
    name = f"full-{mappers}" + ("" if args.trained_native else "-stock-native")
    path = first.output(RESULTS, "question-routing", first.models, name, ".json")
    identity = first.identity(first.models, device=False) | {
        "mappers": ",".join(f"{setup}:{contexts[setup].recipe.name}" for setup in SETUPS),
        "trained_native": str(args.trained_native),
        "clusters": ",".join(f"{setup}:{clusters[setup]}" for setup in SETUPS),
        "prompt_embeddings": ",".join(embedded),
    }
    fields = {
        "mechanisms": {
            mechanism: [f"{setup}:{option}" for setup in SETUPS for option in options]
            for mechanism, options in MECHANISMS.items()
        },
        "cost_unit": COST_UNIT,
        "questions": dict(tables["up"].group_by("task").len().sort("task").rows()),
        "budgets": BUDGETS,
        "curves": curves,
        "at_budgets": reached,
        "alone": alone,
    }
    first.write_result(path, identity, fields)
    print(f"saved {path}", flush=True)


# Each setup's table restricted to the questions both answered, in one order, so a row is the same
# question in every table.
def shared_questions(tables: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    keys = ["task", "question_id"]
    shared = tables["up"].select(keys).join(tables["down"].select(keys), on=keys)
    if shared.is_empty():
        raise SystemExit("the two directions answered no question in common")
    aligned: dict[str, pl.DataFrame] = {}
    for setup, table in tables.items():
        print(f"{setup}: {len(shared)} of {len(table)} questions shared", flush=True)
        aligned[setup] = shared.join(table, on=keys, how="left", maintain_order="left")
    return aligned


# Per-setup columns stacked as branches, in SETUPS order.
def branches(
    per_setup: dict[str, Float[np.ndarray, "question option"]],
) -> Float[np.ndarray, "question branch option"]:
    return np.stack([per_setup[setup] for setup in SETUPS], 1)


if __name__ == "__main__":
    main()
