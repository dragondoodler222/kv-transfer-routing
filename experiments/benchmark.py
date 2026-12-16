# Runs benchmarks per arm, saving each (arm, task) immediately for crash recovery.
# Parallel runs must use disjoint --tasks because atomic renames still race on the same file.

import shutil
import statistics
import time
from argparse import Namespace
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from experiments import engines
from experiments.config import RESULTS, Model
from experiments.context import Context
from experiments.recipes import unfit
from experiments.tasks import (
    NATIVE,
    TASKS,
    arm_directories,
    benchmark_tasks,
    hands_off,
    task_settings,
)
from kvrelay.evaluation.benchmarks import run_benchmark
from kvrelay.evaluation.features import FeatureWriter, feature_metadata, saved_prompts
from kvrelay.evaluation.records import (
    Record,
    ResultDir,
    RouteInfo,
    TaskRun,
    metadata,
)
from kvrelay.evaluation.suite import Benchmark
from kvrelay.routes import Route


@dataclass(frozen=True, slots=True)
class Arm:
    results: ResultDir
    settings: dict[str, str]


def arms(
    context: Context,
    limit: int | None,
    fit: str | None,
    handoff: bool,
    *,
    trained_native: bool = False,
    device: bool = True,
) -> dict[Route, Arm]:
    pair = context.pair
    paths = arm_directories(context, limit, handoff, trained_native)
    trained = context.recipe.trained_roles if trained_native else ()

    def native(route: Route, model: Model) -> Arm:
        if route in trained:
            # The trained weights belong to the recipe's fit, so the arm reruns when it refits.
            assert fit is not None
            info = RouteInfo(f"{context.recipe.name}-{route}-{NATIVE}", model.name, model.name)
            identity = context.identity(context.models, context.recipe, device=device)
            settings = task_settings(limit, {"mapper_fit": fit}, records=True)
        else:
            info = RouteInfo(NATIVE, model.name, model.name)
            identity = context.identity([model], device=device)
            settings = task_settings(limit, {}, records=True)
        results = ResultDir(
            paths[route], identity, info, partial(context.replaces, identity=identity, quiet=True)
        )
        return Arm(results, settings)

    every = {
        Route.SOURCE: native(Route.SOURCE, pair.source),
        Route.TARGET: native(Route.TARGET, pair.target),
    }
    if fit is not None:
        recipe = context.recipe
        info = RouteInfo(recipe.name, pair.source.name, pair.target.name)
        identity = context.identity(context.models, recipe, device=device)
        settings = task_settings(limit, {"mapper_fit": fit}, handoff, records=True)
        every[Route.TRANSFER] = Arm(
            ResultDir(
                paths[Route.TRANSFER],
                identity,
                info,
                partial(context.replaces, identity=identity, quiet=True),
            ),
            settings,
        )
    return every


def replaced(context: Context, arms: Mapping[Route, Arm], todo: Mapping[str, set[Route]]) -> None:
    from kvrelay.evaluation.records import SCHEMA_VERSION

    for task, routes in todo.items():
        for route in routes:
            arm = arms[route]
            path = arm.results.directory / f"{task}.parquet"
            if path.exists():
                saved = metadata(path)
                if saved.get("schema_version") != str(SCHEMA_VERSION):
                    continue
                context.replaces(path, saved, arm.results.identity)


# Router features of a task's transferred source prompts. Mappers reading the same stock source
# share them; a trained source's are the recipe's own.
def feature_directory(context: Context, task: str) -> Path:
    if Route.SOURCE in context.recipe.trained_roles:
        name = f"{context.recipe.name}-{task}"
        return context.output(RESULTS, "features", context.models, name)
    return context.output(RESULTS, "features", [context.pair.source], task)


def feature_identity(context: Context) -> dict[str, str]:
    if Route.SOURCE in context.recipe.trained_roles:
        fit = context.recipe.fit_id(context)
        assert fit is not None
        return context.identity(context.models, context.recipe) | {"mapper_fit": fit}
    return context.identity([context.pair.source])


# Whether a task's saved transfer records read source prompts with no saved features.
def lacks_features(context: Context, arm: Arm, task: str) -> bool:
    hashes = arm.results.records(task)["source_token_hashes"].explode().drop_nulls()
    return not set(hashes.to_list()) <= saved_prompts(feature_directory(context, task))


def feature_writer(context: Context, task: str) -> FeatureWriter:
    directory = feature_directory(context, task)
    identity = feature_identity(context)
    saved = feature_metadata(directory)
    if saved is not None and context.replaces(directory, saved, identity):
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return FeatureWriter(directory, identity, context.shapes[0].rope)


# Scans every arm, even unchosen ones, so mismatched saved files are refused before models load.
# `lacks(task)` says whether the transfer arm's saved records of a task miss their features.
def plan(
    arms: Mapping[Route, Arm],
    routes: Sequence[Route],
    only: set[str] | None,
    lacks: Callable[[str], bool] | None = None,
) -> dict[str, set[Route]]:
    saved = {route: arm.results.tasks() for route, arm in arms.items()}
    todo: dict[str, set[Route]] = {}
    for task in (t.task for t in TASKS):
        todo[task] = set()
        if only is not None and task not in only:
            continue
        for route in routes:
            arm = arms[route]
            if task not in arm.settings:
                continue
            run = saved[route].get(task)
            stale = run is None or run.settings != arm.settings[task]
            if stale or (route is Route.TRANSFER and lacks is not None and lacks(task)):
                todo[task].add(route)
    return todo


# Paired tests require every arm to answer the exact same questions.
def check_questions(
    task: str, results: Mapping[Route, list[Record]], arms: Mapping[Route, Arm]
) -> None:
    first = next(iter(results.values()))
    ran = sorted(record.question_id for record in first)
    for route, arm in arms.items():
        saved = arm.results.tasks().get(task)
        if route in results or saved is None or saved.settings != arm.settings[task]:
            continue
        if sorted(arm.results.records(task)["question_id"].to_list()) != ran:
            raise SystemExit(f"{task}: the saved {route} records answered other questions")


def pending_tasks(
    context: Context, args: Namespace, *, device: bool = True
) -> tuple[dict[Route, Arm], dict[str, set[Route]]]:
    routes = context.routes(args.routes)
    trained_native = args.trained_native
    if trained_native and (context.mapper_name is None or not context.recipe.trained_roles):
        raise SystemExit("--trained-native needs a mapper whose recipe trains the source or target")
    fitted = Route.TRANSFER in routes or trained_native
    fit = context.recipe.fit_id(context, device=device) if fitted else None
    if fit is None and fitted:
        unfit(context)
    handoff = args.question_handoff
    if handoff and args.tasks is not None and not any(hands_off(task) for task in args.tasks):
        raise SystemExit(f"--question-handoff doesn't apply to any of {sorted(args.tasks)}")
    every = arms(context, args.limit, fit, handoff, trained_native=trained_native, device=device)
    lacks = None
    if args.router_features:
        if context.pair.source.external:
            raise SystemExit("--router-features needs a source we prefill: carried caches skip it")
        if Route.TRANSFER in every:
            lacks = partial(lacks_features, context, every[Route.TRANSFER])
    todo = plan(every, routes, args.tasks, lacks)
    if handoff:
        for task in todo:
            if not hands_off(task):
                todo[task] = set()
    return every, todo


def run(context: Context, args: Namespace) -> None:
    every, todo = pending_tasks(context, args)
    handoff = args.question_handoff
    if any(todo.values()):
        replaced(context, every, todo)
        planned = [f"{task} {sorted(map(str, r))}" for task, r in todo.items() if r]
        print("to run: " + ", ".join(planned), flush=True)
        tasks = benchmark_tasks(args.limit, handoff)
        run_tasks(context, every, todo, tasks, args.trained_native, args.router_features)
    else:
        print("nothing to run: every arm has every task")


def run_tasks(
    context: Context,
    arms: Mapping[Route, Arm],
    todo: Mapping[str, set[Route]],
    tasks: list[Benchmark],
    trained_native: bool = False,
    router_features: bool = False,
) -> None:
    loaded: set[Route] = set()
    for task_routes in todo.values():
        loaded |= task_routes
    # Trained-source/target recipes replace a runner's weights, so stock native routes run apart.
    if Route.TRANSFER in loaded and context.mapper_name is not None and not trained_native:
        for role in context.recipe.trained_roles:
            if role in loaded:
                native = {task: routes & {role} for task, routes in todo.items()}
                rest = {task: routes - {role} for task, routes in todo.items()}
                run_tasks(context, arms, native, tasks)
                run_tasks(context, arms, rest, tasks, router_features=router_features)
                return
    commit = context.commit
    mapper = context.transfer_mapper(loaded)
    with engines.relay(context, loaded, trained_native) as relay:
        target = context.text(context.pair.target)
        source = target if loaded == {Route.TARGET} else context.text(context.pair.source)
        for task in tasks:
            routes = todo[task.task]
            if not routes:
                continue
            start = time.perf_counter()
            retracted_before = relay.retractions
            writer = None
            if router_features and Route.TRANSFER in routes:
                writer = feature_writer(context, task.task)
                relay.on_source_cache = writer.add
            try:
                results = run_benchmark(
                    relay,
                    source,
                    target,
                    mapper,
                    task,
                    [route for route in Route if route in routes],
                )
            finally:
                relay.on_source_cache = None
            # Features land before records, so a crash between them reruns the task.
            if writer is not None:
                writer.flush()
            check_questions(task.task, results, arms)
            # Arms that ran together share elapsed time and retractions.
            seconds = time.perf_counter() - start
            retractions = relay.retractions - retracted_before
            for route, answers in results.items():
                settings = arms[route].settings[task.task]
                done = TaskRun(settings, commit, seconds, retractions)
                arms[route].results.save(task.task, done, answers)
            scores = {str(r): statistics.mean(x.score for x in rs) for r, rs in results.items()}
            fallbacks = sum(record.native_fallback for record in results.get(Route.TRANSFER, []))
            print(
                f"{task.task}: {scores} in {seconds:.0f} s, {retractions} retractions, "
                f"{fallbacks} transfer questions answered natively",
                flush=True,
            )
