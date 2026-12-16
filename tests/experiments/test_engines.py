from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import experiments.serving.cluster
import kvrelay.engine.dense.memory
import kvrelay.engine.relay
from engine.fake_runner import FakeEngine, FakeRunner
from experiments import engines
from experiments.config import ClusterConfig, Pool, RouteConfig, load_cluster, load_pair
from experiments.context import Context
from experiments.recipes import Recipe
from kvrelay.cluster.settings import WorkerConfig
from kvrelay.engine.dense.cache import PAGE_TOKENS, pages_needed
from kvrelay.engine.dense.runner import CHUNK_TOKENS
from kvrelay.engine.relay import INFLIGHT_STEPS, Relay
from kvrelay.models import ModelShape
from kvrelay.routes import Route

SOURCE = replace(ModelShape.features(28, 1024, 1000), rotary=True)
TARGET = replace(ModelShape.features(48, 512, 1000), rotary=True)
S, T, X = Route.SOURCE, Route.TARGET, Route.TRANSFER


@pytest.fixture
def stand_ins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Context, "path", lambda _, model: Path(model.name))
    monkeypatch.setattr(Recipe, "saved", lambda *_, **__: Path("mapper.safetensors"))


def _context(pair: str, mapper: str) -> Context:
    context = Context(load_pair(pair), mapper)
    context.__dict__["shapes"] = (SOURCE, TARGET)
    return context


EXPORTS = 32768


# Pinned (share, fixed_tokens, reserve_bytes, captures, checkpoint) budgets.
@pytest.mark.parametrize(
    ("pair", "mapper", "routes", "expected"),
    [
        (
            "qwen3-1.7b-32b",
            "recolor-kl-format-mix-2m-short",
            (S, T, X),
            {
                S: (1.0, EXPORTS, 0, True, "Qwen/Qwen3-1.7B"),
                T: (2.0, 0, 1644118016, False, "Qwen/Qwen3-32B"),
            },
        ),
        (
            "qwen3-1.7b-32b",
            "recolor-kl-format-mix-2m-short",
            (T,),
            {T: (1.0, 0, 0, False, "Qwen/Qwen3-32B")},
        ),
    ],
)
def test_relay_budgets_stay_pinned(
    monkeypatch: pytest.MonkeyPatch,
    stand_ins: None,
    pair: str,
    mapper: str,
    routes: tuple[Route, ...],
    expected: dict[Route, tuple[float, int, int, bool, str]],
) -> None:
    planned: dict[Route, tuple[float, int, int, bool, str]] = {}

    def shared_runners(plans: dict[Route, Any], *_: object, **__: object) -> dict[Route, Any]:
        for role, plan in plans.items():
            planned[role] = (
                plan.share,
                plan.tokens,
                plan.reserve_bytes,
                plan.captures,
                str(plan.path),
            )
        return {}

    monkeypatch.setattr(kvrelay.engine.dense.memory, "shared_runners", shared_runners)
    engines.runners(_context(pair, mapper), routes)
    assert planned == expected


def test_trained_native_serves_native_routes_on_trained_weights(
    monkeypatch: pytest.MonkeyPatch, stand_ins: None
) -> None:
    paths: dict[Route, str] = {}

    def shared_runners(plans: dict[Route, Any], *_: object, **__: object) -> dict[Route, Any]:
        paths.update({role: str(plan.path) for role, plan in plans.items()})
        return {}

    monkeypatch.setattr(kvrelay.engine.dense.memory, "shared_runners", shared_runners)
    monkeypatch.setattr(Recipe, "model_path", lambda _, __, role, **___: Path(f"trained-{role}"))
    context = _context("qwen3-32b-4b", "recolor-kl-d3-tgt-attn-qh-native")
    with pytest.raises(ValueError, match="cannot serve native target"):
        engines.runners(context, (T, X))
    engines.runners(context, (T, X), trained_native=True)
    assert paths == {S: "Qwen/Qwen3-32B", T: "trained-target"}
    paths.clear()
    engines.runners(context, (T,), trained_native=True)
    assert paths == {T: "trained-target"}


SMALL, LARGE = "Qwen/Qwen3-4B", "Qwen/Qwen3-30B-A3B"

_SYNTHETIC_CLUSTERS = {
    "split": ClusterConfig(
        name="split",
        gpu="B300",
        pools={"prefill": Pool("target", 2), "decode": Pool("target", 6)},
        routes={"split": RouteConfig(decode="decode", prefill="prefill")},
    ),
    "pair": ClusterConfig(
        name="pair",
        gpu="B300",
        pools={"pair": Pool("both", 8)},
        routes={
            "transfer": RouteConfig(decode="pair", prefill="pair"),
            "target": RouteConfig(decode="pair", model="target"),
            "source": RouteConfig(decode="pair", model="source"),
        },
    ),
    "transfer-only": ClusterConfig(
        name="transfer-only",
        gpu="H100",
        pools={"source": Pool("source", 1), "target": Pool("target", 1)},
        routes={
            "transfer": RouteConfig(decode="target", prefill="source"),
            "target": RouteConfig(decode="target"),
        },
    ),
}


@pytest.mark.parametrize(
    ("cluster", "pool", "expected", "checkpoints"),
    [
        ("transfer-only", "source", ({S: 0.0}, {S: EXPORTS}, {S: 0}), {S: SMALL}),
        ("transfer-only", "target", ({T: 2.0}, {T: 0}, {T: 1644118016}), {T: LARGE}),
        ("split", "prefill", ({S: 0.0}, {S: EXPORTS}, {S: 0}), {S: LARGE}),
        ("split", "decode", ({T: 1.0}, {T: 0}, {T: 1644068864}), {T: LARGE}),
        (
            "pair",
            "pair",
            ({S: 1.0, T: 2.0}, {S: EXPORTS, T: 0}, {S: 0, T: 1644118016}),
            {S: SMALL, T: LARGE},
        ),
        ("disaggregated-1-1-h100", "source", ({S: 1.0}, {S: EXPORTS}, {S: 0}), {S: SMALL}),
        ("disaggregated-1-1-h100", "target", ({T: 2.0}, {T: 0}, {T: 1644118016}), {T: LARGE}),
        ("target-only-2-h100", "target", ({T: 1.0}, {T: 0}, {T: 0}), {T: LARGE}),
        ("source-only-8-b300", "source", ({T: 1.0}, {T: 0}, {T: 0}), {T: SMALL}),
        ("target-only-8-b300", "target", ({T: 1.0}, {T: 0}, {T: 0}), {T: LARGE}),
    ],
)
def test_cluster_budgets_stay_pinned(
    stand_ins: None,
    cluster: str,
    pool: str,
    expected: tuple[dict[Route, float], dict[Route, int], dict[Route, int]],
    checkpoints: dict[Route, str],
) -> None:
    config = _SYNTHETIC_CLUSTERS.get(cluster) or load_cluster(cluster)
    context = _context("qwen3-4b-30b-a3b", "recolor-kl-format-mix-2m-short")
    chosen = experiments.serving.cluster.plans(context, config, list(config.routes))
    size = experiments.serving.cluster.pool_bytes(context, config, chosen, pool)
    worker = WorkerConfig(pool, pool, "tcp://127.0.0.1:1", "tcp://*:2", "tcp://127.0.0.1:2", size)
    settings = experiments.serving.cluster.dense_settings(context, config, chosen, pool, worker)
    assert (settings.shares, settings.tokens, settings.reserves) == expected
    assert settings.checkpoints == checkpoints


def test_export_room_follows_the_context() -> None:
    export_tokens = kvrelay.engine.dense.memory.export_tokens
    assert export_tokens(32768) == EXPORTS
    assert export_tokens(40001) == 626 * PAGE_TOKENS
    assert export_tokens(2048) == 256 * PAGE_TOKENS


def _exporting(monkeypatch: pytest.MonkeyPatch, context_length: int) -> tuple[Relay, FakeEngine]:
    engine = FakeEngine()
    monkeypatch.setattr(kvrelay.engine.relay, "Engine", lambda *_, **__: engine)
    pages = kvrelay.engine.dense.memory.export_tokens(context_length) // PAGE_TOKENS
    source = FakeRunner(
        1, pages=pages, chunk_tokens=CHUNK_TOKENS, context_length=context_length, max_batch_size=8
    )
    return Relay(source, None), engine


@pytest.mark.parametrize("context_length", [2048, 32768])
def test_export_room_fits_what_the_relay_has_in_flight(
    monkeypatch: pytest.MonkeyPatch, context_length: int
) -> None:
    run, _ = _exporting(monkeypatch, context_length)
    side = run._sides[S]  # pyright: ignore[reportPrivateUsage]
    assert isinstance(side.runner, FakeRunner)
    capacity = side.runner.cache_layout.parent_capacity * PAGE_TOKENS
    length = min(1000, context_length - 1)
    for first in range(64):
        run.export([first] + [7] * (length - 1), length)
    run._enqueue_tickets(run._tickets)  # pyright: ignore[reportPrivateUsage]
    started = run._admit_from_lane(run._source_lane)  # pyright: ignore[reportPrivateUsage]
    assert started == INFLIGHT_STEPS * CHUNK_TOKENS // length
    assert started * pages_needed(length) * PAGE_TOKENS <= capacity

    run, _ = _exporting(monkeypatch, context_length)
    side = run._sides[S]  # pyright: ignore[reportPrivateUsage]
    assert isinstance(side.runner, FakeRunner)
    longest = [1] * (context_length - 1)
    run.export(longest, len(longest))
    run._enqueue_tickets(run._tickets)  # pyright: ignore[reportPrivateUsage]
    assert run._admit_from_lane(run._source_lane) == 1  # pyright: ignore[reportPrivateUsage]
    assert pages_needed(len(longest) + 1) <= side.runner.cache_layout.parent_capacity
