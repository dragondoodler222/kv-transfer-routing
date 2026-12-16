# Builds single-GPU DenseRunner pairs and warmed-up Relay instances for fitting and benchmarking.

from collections.abc import Collection
from typing import TYPE_CHECKING

from experiments.context import Context
from kvrelay.routes import Route

if TYPE_CHECKING:
    from kvrelay.engine.dense.runner import DenseRunner
    from kvrelay.engine.relay import Relay


# With `trained_native`, a trained role's runner has its trained weights for native routes too.
def runners(
    context: Context, routes: Collection[Route] = tuple(Route), trained_native: bool = False
) -> "tuple[DenseRunner | None, DenseRunner | None]":
    import torch

    from kvrelay.engine.dense.memory import RunnerPlan, budget, shared_runners

    pair = context.pair
    external = pair.source.external is not None
    settings = pair.runners
    served = [
        (role, route)
        for role in (Route.SOURCE, Route.TARGET)
        if not (external and role == Route.SOURCE)
        for route in routes
    ]
    mapped = [context.shapes[0]] if Route.TRANSFER in routes else []
    sized = budget(served, settings.context_length, mapped)
    models = {Route.SOURCE: pair.source, Route.TARGET: pair.target}
    trained = (
        context.recipe.trained_roles
        if (Route.TRANSFER in routes or trained_native) and context.mapper_name is not None
        else ()
    )
    for role in trained:
        if role in routes and not trained_native:
            raise ValueError(
                f"cannot serve native {role} and a trained-{role} transfer in one relay"
            )
    plans = {
        role: RunnerPlan(
            context.recipe.model_path(context, role)
            if role in trained
            else context.path(models[role]),
            share,
            role == Route.SOURCE,
            sized.reserves[role],
            sized.tokens[role],
        )
        for role, share in sized.shares.items()
    }
    try:
        built = shared_runners(
            plans,
            torch.device("cuda"),
            memory=settings.memory,
            max_batch_size=settings.max_batch,
            context_length=settings.context_length,
            cuda_graphs=settings.cuda_graphs,
        )
    except MemoryError as error:
        raise SystemExit(str(error)) from None
    return built.get(Route.SOURCE), built.get(Route.TARGET)


# Load the mapper before models to fail fast if missing; close relay if warm-up fails.
def relay(
    context: Context, routes: Collection[Route] = tuple(Route), trained_native: bool = False
) -> "Relay":
    from kvrelay.engine.relay import Relay

    name = context.transfer_mapper(routes)
    mappers = {name: context.recipe.load(context)} if name is not None else {}
    built = Relay(*runners(context, routes, trained_native), mappers)
    try:
        _warm_up_kernels(built, routes, name)
    except BaseException:
        built.__exit__(None, None, None)
        raise
    return built


def _warm_up_kernels(relay: "Relay", routes: Collection[Route], mapper: str | None) -> None:
    from resin import SamplingParams

    from kvrelay.engine.relay import Ticket

    sampling = SamplingParams(max_output_tokens=2, temperature=0.0)
    prompt = list(range(1, 65))
    for route in routes:
        relay.submit(Ticket(prompt, route, sampling, mapper=mapper))
    relay.run()
    relay.clear_prefix_cache()
