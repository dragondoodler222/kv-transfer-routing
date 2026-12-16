# Command registry, CLI argument schemas, and pre-flight validation checks.
# Command targets are imported lazily so local CLI commands stay fast and lightweight.

import json
import math
from argparse import ArgumentParser, ArgumentTypeError, Namespace
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Any, Literal

from experiments.config import ClusterConfig, Pair, load_cluster
from experiments.data.corpora import corpora
from experiments.tasks import TASKS
from kvrelay.routes import Route

if TYPE_CHECKING:
    from experiments.context import Context


def _int_at_least(minimum: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        value = int(text)
        if value < minimum:
            raise ArgumentTypeError(f"must be at least {minimum}, got {value}")
        return value

    return parse


positive_int = _int_at_least(1)
non_negative_int = _int_at_least(0)


def positive_number(text: str) -> float:
    value = float(text)
    if not (math.isfinite(value) and value > 0):
        raise ArgumentTypeError(f"must be a positive finite number, got {value}")
    return value


def names(text: str) -> list[str]:
    result = list(dict.fromkeys(part.strip() for part in text.split(",") if part.strip()))
    if not result:
        raise ArgumentTypeError("give at least one name")
    return result


def _known_names(text: str, kind: str, known: list[str]) -> list[str]:
    asked = names(text)
    unknown = [name for name in asked if name not in set(known)]
    if unknown:
        raise ArgumentTypeError(f"unknown {kind} {unknown}; choose from {', '.join(known)}")
    return asked


def routes(text: str) -> list[Route]:
    return [Route(name) for name in _known_names(text, "routes", list(Route))]


def tasks(text: str) -> set[str]:
    return set(_known_names(text, "tasks", [t.task for t in TASKS]))


def add_limit(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--limit",
        type=positive_int,
        help="questions per subtask (a limited run gets its own files)",
    )


def benchmark_arguments(parser: ArgumentParser) -> None:
    add_limit(parser)
    parser.add_argument(
        "--tasks",
        type=tasks,
        help="run only these tasks, skipping (arm, task) pairs already saved with these settings",
    )
    parser.add_argument(
        "--routes",
        type=routes,
        help="run only these arms: source, target, transfer (default: all of them, or the "
        "natives alone with mapper none)",
    )
    parser.add_argument(
        "--trained-native",
        action="store_true",
        help="answer the native arms of roles the mapper trains on its trained weights, saved "
        "apart from the stock natives",
    )
    parser.add_argument(
        "--router-features",
        action="store_true",
        help="save key and value summaries of every transferred source prompt for routers, "
        "rerunning transfers whose features are missing",
    )
    add_question_handoff(parser)


def add_cluster(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--cluster",
        required=True,
        help="a cluster name, such as target-only-4-h200 (see `make list`)",
    )
    parser.add_argument("--routes", type=names, help="the cluster's routes to load (default all)")


# str() preserves the CLI --data value stored in results and parsed by verify/serving.py.
@dataclass(frozen=True)
class PromptSource:
    kind: Literal["corpus", "fit", "benchmarks"]
    name: str = ""

    @property
    def captured(self) -> bool:
        return self.kind != "corpus"

    def __str__(self) -> str:
        if self.kind == "benchmarks":
            return f"benchmarks:{self.name}"
        return self.name if self.kind == "corpus" else "fit"


def prompt_source(text: str) -> PromptSource:
    if text == "fit":
        return PromptSource("fit")
    kind, _, task = text.partition(":")
    if kind == "benchmarks" and task in {t.task for t in TASKS}:
        return PromptSource("benchmarks", task)
    if text in corpora():
        return PromptSource("corpus", text)
    raise ArgumentTypeError(f"--data is a corpus, fit or benchmarks:<task>, not {text!r}")


def shares(text: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for part in text.split(","):
        name, _, share = part.partition("=")
        if not name.strip() or not share:
            raise ArgumentTypeError(f"give each route a share, as route=share, not {part!r}")
        if name.strip() in result:
            raise ArgumentTypeError(f"{name.strip()} has two shares")
        result[name.strip()] = positive_number(share)
    return result


def _common_serve_args(parser: ArgumentParser) -> None:
    add_cluster(parser)
    load = parser.add_mutually_exclusive_group(required=True)
    load.add_argument("--rate", type=positive_number, help="requests per second, Poisson")
    load.add_argument("--concurrency", type=positive_int, help="requests in flight at once")
    parser.add_argument("--requests", type=positive_int, default=512)
    parser.add_argument("--new-tokens", type=positive_int, default=256)
    parser.add_argument(
        "--prompt-tokens", type=positive_int, help="pack the corpus's prompts into this many tokens"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--slo-ttft", type=positive_number, help="seconds, for goodput")
    parser.add_argument("--slo-tpot", type=positive_number, help="seconds, for goodput")
    parser.add_argument("--name", help="the results' name (default: cluster, routes, workload)")


def bench_serve_arguments(parser: ArgumentParser) -> None:
    _common_serve_args(parser)
    parser.add_argument(
        "--mix",
        type=shares,
        help="one workload over several routes, each request's route drawn by share, e.g. "
        "transfer=3,target=1 (replaces --routes, which times routes one after another)",
    )
    parser.add_argument(
        "--suffix-tokens",
        type=positive_int,
        default=1,
        help="prompt tokens a transfer computes itself after the carried cache",
    )
    parser.add_argument(
        "--data",
        type=prompt_source,
        default="format-mix",
        help="the corpus prompts come from, or an external source's captures: the mapper's fit "
        "prompts (fit) or a benchmark task's (benchmarks:longbench_hotpotqa)",
    )
    parser.add_argument(
        "--repeat-prompts",
        action="store_true",
        help="cycle stored prompts when --requests exceeds the capture size, giving each request a "
        "unique cache salt so repeated prompts never hit the prefix cache",
    )


def bench_vllm_arguments(parser: ArgumentParser) -> None:
    _common_serve_args(parser)
    parser.add_argument(
        "--data",
        type=prompt_source,
        default="format-mix",
        help="the corpus prompts come from",
    )
    parser.add_argument(
        "--ep",
        action="store_true",
        help="enable vLLM expert parallelism (always enabled for an external source)",
    )
    parser.add_argument(
        "--mtp-tokens",
        type=non_negative_int,
        default=None,
        help="override MTP draft tokens (default: the external source's, 0 otherwise)",
    )
    parser.add_argument(
        "--vllm-args",
        default=None,
        help='extra flags forwarded verbatim to `vllm serve`, e.g. "--gpu-memory-utilization 0.9"',
    )


def serve_arguments(parser: ArgumentParser) -> None:
    add_cluster(parser)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--token", help="require `Authorization: Bearer TOKEN`")
    parser.add_argument(
        "--drain",
        action="store_true",
        help="on SIGINT or SIGTERM, refuse new requests and finish those in flight before stopping",
    )


def report_arguments(parser: ArgumentParser) -> None:
    add_limit(parser)
    add_question_handoff(parser)


def add_question_handoff(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--question-handoff",
        action="store_true",
        help="on transfers, the target computes each prompt's question itself, in tasks with "
        "worked examples or passages before it (an arm of its own)",
    )


# The routes a serving command asks for: its mix's routes, else --routes, else None for all.
def asked_routes(args: Namespace | None) -> list[str] | None:
    mix = getattr(args, "mix", None)
    if mix:
        return list(mix)
    return getattr(args, "routes", None)


def _reject_external_ridge(context: "Context", what: str) -> None:
    if context.pair.source.external_source is not None:
        raise SystemExit(f"{what} with an external source uses its own mappers, not Ridge recipes")


def check_routes(context: "Context", args: Namespace) -> None:
    selected = context.routes(args.routes)
    if Route.TRANSFER in selected:
        _reject_external_ridge(context, "a transfer")
        _ = context.recipe
    if context.pair.source.external and Route.SOURCE in selected:
        raise SystemExit("an external source runs elsewhere: it has no native route here")


def check_fit(context: "Context", args: Namespace) -> None:
    from experiments.__main__ import uncached

    _reject_external_ridge(context, "a fit")
    recipe = context.recipe
    try:
        config_path = context.file(context.pair.source, "config.json")
    except Exception as error:
        if uncached(error):
            return
        raise
    config = json.loads(config_path.read_text())
    count = config["num_hidden_layers"]
    if recipe.k > count:
        raise SystemExit(f"ridge k is {recipe.k}, but the source has only {count} layers")


def check_cluster(
    context: "Context", name: str, asked: list[str] | None
) -> tuple[ClusterConfig, list[str]]:
    from experiments.serving.cluster import plan_cluster

    try:
        cluster, selected, _ = plan_cluster(context, name, asked)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if any(cluster.maps(route) for route in selected):
        if context.pair.source.external_source is not None:
            if context.mapper_name is None:
                raise SystemExit("a transfer route needs a mapper, not none")
        else:
            _ = context.recipe
    return cluster, selected


def check_bench_serve(context: "Context", args: Namespace) -> None:
    mix, data = args.mix, args.data
    if mix and args.routes:
        raise SystemExit("--mix names its routes; leave out --routes")
    if mix and "mix" in mix:
        raise SystemExit("a mix's summary is named mix: rename the cluster's route")
    asked = list(mix) if mix else args.routes
    cluster, selected = check_cluster(context, args.cluster, asked)
    replay = cluster.uses_replay(selected)
    if replay and not data.captured and args.prompt_tokens is None:
        raise SystemExit(
            "a replay cluster serves captures: give --data fit, benchmarks:<task>, "
            "or a corpus with --prompt-tokens"
        )
    if data.captured and args.prompt_tokens:
        raise SystemExit("--prompt-tokens packs a corpus's prompts, not captured ones")
    if getattr(args, "repeat_prompts", False) and not (data.captured or replay):
        raise SystemExit(
            "--repeat-prompts cycles captured prompts; give --data fit, benchmarks:<task>, "
            "or a replay cluster"
        )
    if data.captured and not context.pair.source.external:
        raise SystemExit(f"--data {data} reads an external source's captures: this pair has none")
    if data.kind == "fit":
        if context.pair.source.external_source is None:
            _ = context.recipe
        elif context.mapper_name is None:
            raise SystemExit("this needs a mapper, not none")
    context_length = context.pair.runners.context_length
    prompt_tokens = getattr(args, "prompt_tokens", None)
    suffix_tokens = getattr(args, "suffix_tokens", 1)
    if prompt_tokens is not None:
        if prompt_tokens >= context_length - 1:
            raise SystemExit(f"a prompt of {prompt_tokens} tokens can't decode in {context_length}")
        if prompt_tokens <= suffix_tokens:
            raise SystemExit(
                f"--prompt-tokens ({prompt_tokens}) must exceed --suffix-tokens ({suffix_tokens})"
            )


def check_bench_vllm(context: "Context", args: Namespace) -> None:
    from experiments.baselines.vllm.bench import native_routes, parse_extra_args, plan_servers

    if args.data.captured:
        raise SystemExit("bench-vllm reads corpus prompts, not external captures")
    cluster = load_cluster(args.cluster)
    selected = native_routes(cluster, args.routes)
    servers = plan_servers(
        context,
        cluster,
        selected,
        expert_parallel=args.ep,
        mtp_tokens=args.mtp_tokens,
        extra_args=parse_extra_args(args.vllm_args),
    )
    prompt_tokens = getattr(args, "prompt_tokens", None)
    if prompt_tokens is not None:
        context_length = min(server.context_length for server in servers)
        if prompt_tokens + args.new_tokens > context_length:
            raise SystemExit(
                f"{prompt_tokens} prompt + {args.new_tokens} output tokens exceeds {context_length}"
            )


def check_serve(context: "Context", args: Namespace) -> None:
    cluster, selected = check_cluster(context, args.cluster, args.routes)
    if cluster.uses_replay(selected):
        raise SystemExit("serve can't use a replay cluster without stored prompts; use bench-serve")


@dataclass(frozen=True, slots=True)
class Command:
    target: str
    help: str
    arguments: Callable[[ArgumentParser], None] = lambda _: None
    launch: Literal["run", "cluster", "serve"] | None = "run"
    # Default offline to skip Hub revision checks. Streaming commands set offline=False.
    offline: bool = True
    checks: Callable[["Context", Namespace], None] | None = None
    writes: bool = True
    modal_app: str | None = None

    def run(self, context: "Context", args: Namespace) -> None:
        self.check(context, args)
        resolve(self.target)(context, args)

    def check(self, context: "Context", args: Namespace) -> None:
        if self.checks is not None:
            self.checks(context, args)

    def app(self, pair: Pair, args: Namespace | None = None, mapper_name: str | None = None) -> str:
        if self.modal_app is not None:
            return self.modal_app
        if (
            self.launch in ("cluster", "serve")
            and (external := pair.source.external_source) is not None
        ):
            cluster = getattr(args, "cluster", None)
            if cluster is not None:
                config = load_cluster(cluster)
                asked = asked_routes(args)
                selected = (
                    list(asked)
                    if asked is not None
                    else [r for r in config.routes if mapper_name is not None or not config.maps(r)]
                )
                pools = [config.pools[name] for name in config.used_pools(selected)]
                if not any(pool.model in ("source", "both") and not pool.replay for pool in pools):
                    return "modal_app.py"
            return external.modal_app
        return "modal_app.py"

    def how(self, pair: str, mapper: str, name: str) -> str:
        if self.launch is None:
            return f"{name} runs locally: make {name} PAIR={pair} MAPPER={mapper}"
        if self.launch == "run":
            target = name if name in ("fit", "benchmark") else f'run ARGS="{name} ..."'
            return f"{name} needs a GPU. Run it on Modal: make {target} PAIR={pair} MAPPER={mapper}"
        if self.launch == "serve":
            return (
                f"{name} needs a cluster's GPUs. Run it on Modal: "
                f"make serve PAIR={pair} MAPPER={mapper} CLUSTER=..."
            )
        return (
            f"{name} needs a cluster's GPUs. Run it on Modal: "
            f'make run PAIR={pair} MAPPER={mapper} CLUSTER=... ARGS="{name} ..."'
        )


def fit_arguments(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--max-steps",
        type=positive_int,
        help="run at most N optimizer steps as a timing/VRAM sanity check without saving",
    )
    parser.add_argument(
        "--prep-only",
        action="store_true",
        help=(
            "fit the base mapper and cache teacher continuations/hiddens, then exit before training"
        ),
    )


COMMANDS = {
    "fit": Command(
        "experiments.fit:run",
        "fit the mapper and report it on held-out data",
        fit_arguments,
        offline=False,
        checks=check_fit,
    ),
    "benchmark": Command(
        "experiments.benchmark:run",
        "run the benchmarks on the pair's arms",
        benchmark_arguments,
        checks=check_routes,
    ),
    "bench-serve": Command(
        "experiments.serving.bench:run",
        "serve the pair on a cluster of GPUs under load, per route",
        bench_serve_arguments,
        launch="cluster",
        offline=False,
        checks=check_bench_serve,
    ),
    "bench-vllm": Command(
        "experiments.baselines.vllm.bench:run",
        "serve native cluster routes on unmodified vLLM under load, per route",
        bench_vllm_arguments,
        launch="cluster",
        offline=False,
        checks=check_bench_vllm,
        modal_app="experiments/baselines/vllm/vllm_app.py",
    ),
    "serve": Command(
        "experiments.serving.serve:run",
        "serve the pair on a cluster of GPUs over HTTP, for query_cli.py",
        serve_arguments,
        launch="serve",
        checks=check_serve,
        writes=False,
    ),
    "report": Command(
        "experiments.report:run",
        "print saved benchmark scores from results/ (after `make pull`)",
        report_arguments,
        launch=None,
        offline=False,
        writes=False,
    ),
}


def resolve(target: str) -> Any:
    module, name = target.split(":")
    return getattr(import_module(module), name)
