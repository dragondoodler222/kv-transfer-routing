# Score-against-cost frontiers of routers that send each benchmark question of one pair to an
# option: "stay" (the source answers), "transfer" (the target answers from the mapped cache),
# "handoff" (a question-handoff transfer: on tasks with worked examples or passages the target
# computes the question itself, on the rest it is the whole-prompt transfer) or "recompute" (the
# target reads the prompt itself). Every option first pays the source's prefill of the transferable
# prompt, whose cache the router reads. Each mechanism (a subset of the options, MECHANISMS) gets
# frontiers under measured costs, as shares of always recomputing: GPU-seconds per request under
# load on a bench-serve cluster, as seconds per prefilled and per generated token, solved per
# native route from two WORKLOADS. A transfer prefills at the source's rate and decodes at the
# target's (_rates).
# Routers send a question to the option with the best predicted utility less a cost penalty;
# sweeping the penalty traces a frontier. Utilities:
#   knn: each option's score as the mean of the k nearest questions' (cosine similarity on
#     principal components of the last token's keys and values), cross-fitted over question groups
#     (an MMLU subject is one group) with k chosen within the training folds;
#   prompt-knn: the same by prompt embedding (prompt_embeddings), which full.py's routers read
#     before any prefill.
# With --trained-native, the native arms of roles a recipe trains with a native share read the
# trained model's records, so one model serves its native and transfer routes; other recipes'
# native arms read the stock models. A trained model's costs are its stock model's, whose shapes
# and bench-serve rates it shares.
# Beside the frontiers, "alone" has the source and the target answering every question alone,
# without the source prefill routed options pay.
#
#   python -m experiments.question_routing.frontiers --pair qwen3-4b-32b \
#       --mapper recolor-kl-d3-src-full-qh

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from jaxtyping import Float, Shaped
from msgspec.structs import replace

from experiments.benchmark import feature_directory
from experiments.config import RESULTS, load_cluster, load_pair
from experiments.context import Context
from experiments.question_routing.prompt_embeddings import embeddings_path
from experiments.question_routing.routers import (
    Point,
    at_budgets,
    cross_fit,
    envelope,
    knn_cross_fit,
    sweep,
)
from experiments.tasks import TASKS, arm_directories, hands_off
from kvrelay.evaluation.features import load_summaries
from kvrelay.evaluation.records import load
from kvrelay.routes import Route

type Array = np.ndarray
# Expected (generated tokens at the option's mean on the question's benchmark, as a router must
# guess) and actual costs per question, as "cost:<option>" columns.
type Costs = tuple[pl.DataFrame, pl.DataFrame]

OPTIONS = ("stay", "transfer", "handoff", "recompute")
MAPPED = ("transfer", "handoff")
MECHANISMS = {"handoff": ("stay", "handoff", "recompute")}
# bench-serve workloads as (prompt tokens, new tokens): one prefill-heavy, one decode-heavy.
WORKLOADS = ((4096, 128), (1024, 512))
SERVED = "format-mix-tokens{}-concurrency128-n384-out{}-suffix64"
# Tokens scored per answer choice, which records don't keep: estimates.
CHOICE_TOKENS = {"arc_challenge": 6, "hellaswag": 25, "mmlu": 1, "winogrande": 8}
GENERATIVE = {task.task for task in TASKS if task.metric.generative}
# A prompt's features: these summaries at every LAYER_STRIDE-th layer, reduced to COMPONENTS
# principal components.
SUMMARIES = ("keys.last", "values.last")
LAYER_STRIDE = 4
COMPONENTS = 256
BUDGETS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]


# Router inputs per question: principal components of the last token's summaries, and the prompt
# embedding.
@dataclass(frozen=True)
class RouterFeatures:
    last: Float[np.ndarray, "question component"]
    prompt: Float[np.ndarray, "question embedding"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Routing frontiers of one pair")
    parser.add_argument("--pair", required=True)
    parser.add_argument("--mapper", required=True)
    add_options(parser)
    args = parser.parse_args(argv)
    context = Context(load_pair(args.pair), args.mapper, args.replace)
    table, embedded = with_embeddings(context, question_table(context, args.trained_native))
    utility = router_utilities(table, router_features(context, table))["knn"]
    cluster = args.cluster or default_cluster(context)
    paid = measured_costs(context, table, cluster)
    benchmark = table["task"].to_numpy()
    curves: dict[str, list[Point] | list[tuple[float, float]]] = {}
    reached: dict[str, list[float]] = {}
    for mechanism, options in MECHANISMS.items():
        score = columns(table, "score", options)
        planned, spent = option_costs(paid, options)
        unit = float(planned[:, -1].sum()), float(spent[:, -1].sum())
        curves[f"{mechanism}/fixed"] = [
            (float(spent[:, i].sum() / unit[1]), macro_score(score[:, i], benchmark))
            for i in range(len(options))
        ]
        picked = utility[:, [OPTIONS.index(option) for option in options]]
        frontier = envelope(sweep(picked, planned, spent, score, benchmark, unit))
        curves[f"{mechanism}/knn"] = frontier
        reached[f"{mechanism}/knn"] = at_budgets(frontier, BUDGETS)
        print(mechanism, "knn", [round(s, 3) for s in reached[f"{mechanism}/knn"]], flush=True)
    alone: dict[str, dict[str, float]] = {}
    for route in (Route.SOURCE, Route.TARGET):
        model = context.pair.source if route == Route.SOURCE else context.pair.target
        totals = alone_totals(context, route, table, args.trained_native, cluster)
        totals["measured"] /= float(paid[1]["cost:recompute"].sum())
        alone[model.short] = totals
    print("alone", alone, flush=True)
    trained = serves_natively(context, args.trained_native)
    name = context.recipe.name + ("" if trained else "-stock-native")
    path = context.output(RESULTS, "question-routing", context.models, name, ".json")
    identity = context.identity(context.models, device=False) | {
        "mapper": context.recipe.name,
        "trained_native": str(trained),
        "cluster": cluster,
        "prompt_embeddings": embedded,
    }
    fields = {
        "mechanisms": MECHANISMS,
        "questions": dict(table.group_by("task").len().sort("task").rows()),
        "budgets": BUDGETS,
        "curves": curves,
        "at_budgets": reached,
        "alone": alone,
    }
    context.write_result(path, identity, fields)
    print(f"saved {path}", flush=True)


# Options both the per-pair and the two-stage commands take.
def add_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cluster",
        help="the bench-serve cluster measured costs read (default disaggregated-1-3-<gpu>)",
    )
    parser.add_argument(
        "--trained-native",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="read the native records of roles the recipe trains with a native share from the "
        "trained model",
    )
    parser.add_argument("--replace", action="store_true")


def default_cluster(context: Context) -> str:
    return f"disaggregated-1-3-{context.pair.gpu.lower()}"


# Whether the recipe's trained roles serve their native routes: only with a native share.
def serves_natively(context: Context, trained_native: bool) -> bool:
    residual = context.recipe.residual
    return trained_native and residual is not None and residual.native_share is not None


# One row per question every option answered: its task, cross-fitting group, request and token
# counts, the source prompts transfers read, per option its score and generated tokens, and per
# mapped option its transferred tokens.
def question_table(context: Context, trained_native: bool) -> pl.DataFrame:
    natives = arm_directories(
        context, None, trained_native=serves_natively(context, trained_native)
    )
    frames: list[pl.DataFrame] = []
    for task in sorted(task.task for task in TASKS):
        arms = {
            "stay": natives[Route.SOURCE],
            "transfer": natives[Route.TRANSFER],
            "handoff": arm_directories(context, None, hands_off(task))[Route.TRANSFER],
            "recompute": natives[Route.TARGET],
        }
        read = {option: _records(directory, task) for option, directory in arms.items()}
        base = read["recompute"].select(
            "question_id",
            "subtask",
            "prompt_tokens",
            requests=pl.col("prompt_token_hashes").list.len(),
            choices=pl.col("choice_logprobs").list.len().fill_null(0),
        )
        sources = read["transfer"].select(
            "question_id",
            sources=pl.col("source_token_hashes").list.drop_nulls(),
            transferred=pl.col("transferred_tokens").list.mean(),
        )
        base = base.join(sources, on="question_id")
        for option, records in read.items():
            answered = [
                pl.col("score").alias(f"score:{option}"),
                pl.col("generated_tokens").list.len().fill_null(0).alias(f"generated:{option}"),
            ]
            if option in MAPPED:
                moved = pl.col("transferred_tokens").list.mean()
                answered.append(moved.alias(f"transferred:{option}"))
            base = base.join(records.select("question_id", *answered), on="question_id")
        grouped = task in ("mmlu", "mmlu_pro")
        scored = 0 if task in GENERATIVE else CHOICE_TOKENS[task]
        frames.append(
            base.with_columns(
                task=pl.lit(task),
                scored=pl.col("choices") * scored,
                group=pl.lit(f"{task}:")
                + (pl.col("subtask") if grouped else pl.col("question_id")),
            )
        )
    return pl.concat(frames)


# The table with each question's prompt embedding, in the table's order, and the embeddings file's
# name.
def with_embeddings(context: Context, table: pl.DataFrame) -> tuple[pl.DataFrame, str]:
    path = embeddings_path(context)
    if not path.exists():
        raise SystemExit(f"no {path}: run experiments.question_routing.prompt_embeddings first")
    embedded = pl.read_parquet(path).unique(["task", "question_id"], keep="first")
    joined = table.join(
        embedded.select("task", "question_id", "embedding"),
        on=["task", "question_id"],
        how="left",
        maintain_order="left",
    )
    if joined["embedding"].null_count():
        raise SystemExit(f"{path} lacks questions the records answer: run it again with --replace")
    return joined, path.name


# A model answering every question alone: its macro score and its total measured cost.
def alone_totals(
    context: Context, route: Route, table: pl.DataFrame, trained_native: bool, cluster: str
) -> dict[str, float]:
    directory = arm_directories(
        context, None, trained_native=serves_natively(context, trained_native)
    )[route]
    answered: list[pl.DataFrame] = []
    for task in table["task"].unique(maintain_order=True).to_list():
        records = _records(directory, task).select(
            "question_id",
            "score",
            generated=pl.col("generated_tokens").list.len().fill_null(0),
        )
        asked = table.filter(pl.col("task") == task).select("question_id")
        answered.append(asked.join(records, on="question_id", how="left", maintain_order="left"))
    joined = pl.concat(answered)
    if joined["score"].null_count():
        raise SystemExit(f"{directory} lacks questions every option answered")
    requests, prompt, scored = (
        table[column].to_numpy().astype(float) for column in ("requests", "prompt_tokens", "scored")
    )
    generated = joined["generated"].to_numpy().astype(float)
    per_prefilled, per_generated = _rates(context, cluster, route)
    measured = per_prefilled * (requests * prompt + scored) + per_generated * generated
    return {
        "score": macro_score(joined["score"].to_numpy(), table["task"].to_numpy()),
        "measured": float(measured.sum()),
    }


# A task's records, each question once: MMLU repeats 27 questions word for word within their
# subjects, under one id, and joining every option's copies would multiply them.
def _records(directory: Path, task: str) -> pl.DataFrame:
    path = directory / f"{task}.parquet"
    if not path.exists():
        raise SystemExit(f"no {path}: run benchmark for it first")
    return load(path).unique("question_id", keep="first", maintain_order=True)


def columns(
    table: pl.DataFrame, kind: str, options: tuple[str, ...]
) -> Float[np.ndarray, "question option"]:
    return np.stack([table[f"{kind}:{option}"].to_numpy().astype(float) for option in options], 1)


# Expected and actual costs of `options`, one column each.
def option_costs(
    costs: Costs, options: tuple[str, ...]
) -> tuple[Float[np.ndarray, "question option"], Float[np.ndarray, "question option"]]:
    expected, actual = costs
    return columns(expected, "cost", options), columns(actual, "cost", options)


def macro_score(
    score: Float[np.ndarray, " question"], benchmark: Shaped[np.ndarray, " question"]
) -> float:
    return float(np.mean([score[benchmark == b].mean() for b in np.unique(benchmark)]))


# Each question's features from the summaries of its transferred source prompts, averaged over
# them, with the prompt embedding `with_embeddings` joined.
def router_features(context: Context, table: pl.DataFrame) -> RouterFeatures:
    rows: list[Array] = []
    for task in table["task"].unique(maintain_order=True).to_list():
        index, summaries = _summaries(feature_directory(context, task))
        for sources in table.filter(pl.col("task") == task)["sources"].to_list():
            picked = [index[source] for source in sources if source in index]
            if not picked:
                raise SystemExit(f"a {task} question has no saved features: run benchmark again")
            rows.append(summaries[picked].mean(0))
    return RouterFeatures(
        _principal(np.stack(rows)), np.array(table["embedding"].to_list(), dtype=np.float64)
    )


# Every saved prompt's SUMMARIES at every LAYER_STRIDE-th layer, flattened, and each hash's row.
def _summaries(directory: Path) -> tuple[dict[str, int], Float[np.ndarray, "prompt feature"]]:
    index: dict[str, int] = {}
    parts: list[Array] = []
    for name in SUMMARIES:
        rows, values = load_summaries(directory, name)
        if index and rows != index:
            raise SystemExit(f"{directory}'s summaries list different prompts")
        index = rows
        parts.append(values[:, ::LAYER_STRIDE].flatten(1).float().numpy())
    return index, np.concatenate(parts, 1)


# Standardized columns on their top COMPONENTS principal components. A randomized SVD, since an
# exact one of tens of thousands of columns is slow and only the top components matter.
def _principal(x: Float[np.ndarray, "row column"]) -> Float[np.ndarray, "row component"]:
    z = ((x - x.mean(0)) / (x.std(0) + 1e-6)).astype(np.float32)
    basis = z @ np.random.default_rng(0).standard_normal((z.shape[1], COMPONENTS + 32), np.float32)
    for _ in range(2):
        basis, _ = np.linalg.qr(basis)
        basis = z @ (z.T @ basis)
    basis, _ = np.linalg.qr(basis)
    _, _, vt = np.linalg.svd(basis.T @ z, full_matrices=False)
    return (z @ vt[:COMPONENTS].T).astype(np.float64)


# Each router's utility of each of OPTIONS per question.
def router_utilities(
    table: pl.DataFrame, features: RouterFeatures
) -> dict[str, Float[np.ndarray, "question option"]]:
    groups = table["group"].to_list()
    truth = columns(table, "score", OPTIONS)
    neighbours, ks = knn_cross_fit(features.last, truth, groups)
    print("knn folds' k", ks, flush=True)
    prompted, ks = knn_cross_fit(features.prompt, truth, groups)
    print("prompt-knn folds' k", ks, flush=True)
    return {"knn": neighbours, "prompt-knn": prompted}


# Each option's generated tokens per question, or with `expected` the option's out-of-fold mean on
# the question's benchmark (a router told the benchmark): lengths range from a few tokens to over a
# thousand across generative benchmarks.
def _generated(table: pl.DataFrame, expected: bool) -> dict[str, Array]:
    actual = columns(table, "generated", OPTIONS)
    if expected:
        tasks = table["task"].to_numpy()
        onehot = (tasks[:, None] == np.unique(tasks)[None, :]).astype(float)
        actual = cross_fit(onehot, actual, table["group"].to_list())
    return {option: actual[:, i] for i, option in enumerate(OPTIONS)}


# GPU-seconds per question from bench-serve throughput on `cluster`. Recompute also pays the
# source's prefill of the transferable prompt. Bench-serve doesn't serve question handoffs: a
# handoff pays the transfer route's rates on its own tokens, plus the target's prefill of the
# question it computes.
def measured_costs(context: Context, table: pl.DataFrame, cluster: str) -> Costs:
    routes = {"stay": Route.SOURCE, "transfer": Route.TRANSFER, "recompute": Route.TARGET}
    rates = {option: _rates(context, cluster, route) for option, route in routes.items()}
    requests, prompt, transferred, scored, moved = (
        table[column].to_numpy().astype(float)
        for column in ("requests", "prompt_tokens", "transferred", "scored", "transferred:handoff")
    )
    prefilled = requests * prompt + scored
    question = requests * np.maximum(transferred - moved, 0)

    def costs(generated: dict[str, Array]) -> pl.DataFrame:
        paid: dict[str, Array] = {}
        for option, (per_prefilled, per_generated) in rates.items():
            paid[f"cost:{option}"] = per_prefilled * prefilled + per_generated * generated[option]
        paid["cost:recompute"] += rates["stay"][0] * requests * transferred
        per_prefilled, per_generated = rates["transfer"]
        handoff = per_prefilled * prefilled + per_generated * generated["handoff"]
        paid["cost:handoff"] = handoff + rates["recompute"][0] * question
        return pl.DataFrame(paid)

    return costs(_generated(table, expected=True)), costs(_generated(table, expected=False))


# A route's GPU-seconds per prefilled and per generated token: GPUs x wall time / requests at each
# of WORKLOADS, solved as prompt and new tokens' linear costs. A transfer bench-serve run charges
# both pools the whole wall time, so its cost isn't linear in tokens (one pool idles while the
# other bottlenecks): a transfer takes the source's prefill and the target's decode rates instead,
# leaving out the mapping (about 15 ms a request).
def _rates(context: Context, cluster: str, route: Route) -> tuple[float, float]:
    if route == Route.TRANSFER:
        return _rates(context, cluster, Route.SOURCE)[0], _rates(context, cluster, Route.TARGET)[1]
    # bench-serve names its results after the cluster's GPU, which may not be the pair's.
    served = Context(replace(context.pair, gpu=load_cluster(cluster).gpu))
    seconds: list[float] = []
    for prompt, new in WORKLOADS:
        name = f"{cluster}-{route}-{SERVED.format(prompt, new)}"
        path = served.output(RESULTS, "bench-serve", served.models, name, ".json")
        if not path.exists():
            raise SystemExit(
                f"no {path}: run bench-serve on {cluster} with --routes {route} --prompt-tokens "
                f"{prompt} --new-tokens {new} --concurrency 128 --requests 384 --suffix-tokens 64"
            )
        summary: dict[str, Any] = json.loads(path.read_text())["summary"]["routes"][route]
        seconds.append(summary["gpus"] * summary["wall_seconds"] / summary["requests"])
    per_prefilled, per_generated = np.linalg.solve(np.array(WORKLOADS, float), np.array(seconds))
    rates = (
        f"{per_prefilled * 1e6:.2f} us per prefilled, {per_generated * 1e3:.3f} ms per generated"
    )
    print(f"{context.pair.name} {route}: {rates} token", flush=True)
    return float(per_prefilled), float(per_generated)


if __name__ == "__main__":
    main()
