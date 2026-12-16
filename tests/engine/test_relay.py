import contextlib
from pathlib import Path

import pytest
import torch

from helpers import (
    CUDA,
    Reference,
    assert_within_bf16_noise,
    clear_prompts,
    expected_scores,
    greedy,
    random_prompt,
    reference_greedy,
    score_targets,
    scored,
    tiny_runner,
)
from kvrelay.alignment import TokenAlignment
from kvrelay.engine.dense.runner import DenseRunner
from kvrelay.engine.relay import Relay, Ticket
from kvrelay.mappers import IdentityMapper
from kvrelay.routes import Route
from kvrelay.training.hf_models import CausalLM

pytestmark = pytest.mark.gpu


def test_routes_agree(relay: Relay, reference: Reference) -> None:
    prompts = clear_prompts(reference, 150, count=3, new_tokens=10)
    tickets = [
        relay.submit(Ticket(prompt, route, greedy(10), mapper="identity"))
        for prompt in prompts
        for route in Route
    ]
    relay.run()
    for ticket in tickets:
        assert ticket.lease is not None
        assert ticket.lease.take_result() == reference_greedy(reference, ticket.prompt, 10)
    metrics = relay.metrics()
    source, target = metrics[Route.SOURCE], metrics[Route.TARGET]
    assert source is not None
    assert target is not None
    assert source.requests["completed_requests"] == 6, source.requests
    cached = [t.lease.cached_tokens for t in tickets if t.route == Route.SOURCE and t.lease]
    assert cached == [128] * 3, cached
    assert source.runner is not None
    assert target.runner is not None
    assert source.runner.forward_execution_seconds["capture"] > 0
    assert target.runner.forward_execution_seconds["inject"] > 0


@pytest.mark.parametrize("head", [0, 1])
def test_aligned_transfer_matches_native(relay: Relay, reference: Reference, head: int) -> None:
    prompt = clear_prompts(reference, 150, count=1, new_tokens=10)[0]
    length = len(prompt) - 1
    aligned = TokenAlignment(tuple(prompt), length, head, tuple(range(head, length)))
    source = relay.submit(Ticket(prompt, Route.SOURCE, greedy(10)))
    transfer = Ticket(prompt, Route.TRANSFER, greedy(10), mapper="identity", aligned=aligned)
    relay.submit(transfer)
    relay.run()
    expected = reference_greedy(reference, prompt, 10)
    for ticket in (source, transfer):
        assert ticket.lease is not None
        assert ticket.lease.take_result() == expected
    assert source.lease is not None
    assert source.lease.cached_tokens == 128


def test_exported_cache_serves_a_carried_transfer(checkpoint: Path, reference: Reference) -> None:
    prompts = clear_prompts(reference, 150, count=2, new_tokens=10)
    with (
        Relay(tiny_runner(checkpoint), None) as prefill,
        Relay(None, tiny_runner(checkpoint), {"identity": IdentityMapper()}) as decode,
    ):
        exports = [prefill.export(prompt, len(prompt) - 1) for prompt in prompts]
        while prefill.busy:
            prefill.step()
        exported = [export.exported for export in exports]
        assert [kv.tokens if kv else 0 for kv in exported] == [len(p) - 1 for p in prompts]
        tickets: list[Ticket] = []
        finished: set[int] = set()
        for prompt, kv in zip(prompts, exported, strict=True):
            assert kv is not None
            tickets.append(
                decode.submit(
                    Ticket(prompt, Route.TRANSFER, greedy(10), mapper="identity", carried=kv)
                )
            )
            for ticket in decode.step():
                if ticket.lease is not None and ticket.lease.done:
                    finished.add(id(ticket))
        while decode.busy:
            for ticket in decode.step():
                if ticket.lease is not None and ticket.lease.done:
                    finished.add(id(ticket))
        assert finished == {id(ticket) for ticket in tickets}
        for prompt, ticket in zip(prompts, tickets, strict=True):
            assert ticket.lease is not None
            assert ticket.lease.take_result() == reference_greedy(reference, prompt, 10)
            assert ticket.mapped
            assert ticket.carried is None


def test_transfer_scores_answers(relay: Relay, reference: Reference, hf_bf16: CausalLM) -> None:
    context = random_prompt(100)
    positions = range(100, 103)
    tickets = [
        relay.submit(
            Ticket(
                prompt := context + random_prompt(3, seed),
                Route.TRANSFER,
                greedy(0),
                targets=score_targets(prompt, positions),
                mapper=mapper,
                transfer_length=len(context) - 1,
            )
        )
        for seed in range(10, 14)
        for mapper in ("identity", "copy")
    ]
    relay.run()
    got, exact, noisy = [], [], []
    for ticket in tickets:
        assert ticket.lease is not None
        got.append(scored(ticket.lease, positions))
        expected = expected_scores(reference, hf_bf16, ticket.prompt, positions)
        exact.append(expected[0])
        noisy.append(expected[1])
    # Pool across tickets because three positions alone give a noisy mean.
    assert_within_bf16_noise(torch.cat(got), torch.cat(exact), torch.cat(noisy))
    for mapper in ("identity", "copy"):
        cached = sorted(t.lease.cached_tokens for t in tickets if t.mapper == mapper and t.lease)
        assert cached == [0, 64, 64, 64], (mapper, cached)


@pytest.mark.parametrize("routes", [tuple(Route), (Route.TARGET, Route.TRANSFER)])
def test_prefix_reuse(relay: Relay, reference: Reference, routes: tuple[Route, ...]) -> None:
    prompts = clear_prompts(reference, 20, count=2, new_tokens=10, prefix=random_prompt(130))
    tickets = [
        relay.submit(Ticket(prompt, route, greedy(10), mapper="identity"))
        for prompt in prompts
        for route in routes
    ]
    relay.run()
    for ticket in tickets:
        assert ticket.lease is not None
        expected = reference_greedy(reference, ticket.prompt, 10)
        assert ticket.lease.take_result() == expected, (ticket.route, ticket.lease.cached_tokens)
    for route in (Route.TARGET, Route.TRANSFER):
        cached = sorted(t.lease.cached_tokens for t in tickets if t.route == route and t.lease)
        assert cached == [0, 128], (route, cached)
    source = relay.metrics()[Route.SOURCE]
    assert source is not None
    requests = source.requests["completed_requests"]
    assert source.requests["cached_tokens"] == 128 * (requests - 1), source.requests


def test_stop_cancels_generation(relay: Relay, reference: Reference) -> None:
    prompt = clear_prompts(reference, 150, count=1, new_tokens=20)[0]
    expected = reference_greedy(reference, prompt, 20)
    tickets = [
        relay.submit(
            Ticket(prompt, route, greedy(20), mapper="identity", stop=lambda t: len(t) >= 5)
        )
        for route in Route
    ]
    relay.run()
    for ticket in tickets:
        assert ticket.lease is not None
        assert ticket.lease.cancelled
        assert ticket.tokens == expected[:5]


class _StepLimitError(Exception):
    pass


def _overload(checkpoint: Path, steps: int) -> tuple[list[Ticket], int]:
    runner = DenseRunner(checkpoint, CUDA, pages=8, context_length=2048, max_batch_size=32)
    with Relay(None, runner, {}) as relay:
        tickets = [
            relay.submit(Ticket(random_prompt(40, seed), Route.TARGET, greedy(100)))
            for seed in range(32)
        ]
        count = 0

        def step() -> None:
            nonlocal count
            count += 1
            if count > steps:
                raise _StepLimitError

        with contextlib.suppress(_StepLimitError):
            relay.run(step)
        metrics = relay.metrics()[Route.TARGET]
        assert metrics is not None
        return tickets, metrics.requests["retracted_requests"]


def test_overload_finishes(checkpoint: Path) -> None:
    tickets, retracted = _overload(checkpoint, steps=10_000)
    assert retracted > 0
    assert all(len(ticket.tokens) == 100 for ticket in tickets)
