import gc
import logging
import weakref
from collections.abc import Callable, Sequence
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from resin import SamplingParams
from torch import Tensor

import kvrelay.engine.relay as relay
from engine.fake_runner import VOCAB, FakeEngine, FakeRunner, HashMapper, correct
from engine.fake_runner import scores as fake_scores
from helpers import random_prompt
from kvrelay.alignment import TokenAlignment
from kvrelay.engine.dense.cache import PAGE_TOKENS
from kvrelay.engine.relay import TOP_LOGPROBS, Relay, Ticket
from kvrelay.kvcache import SequenceKV
from kvrelay.mappers import KVMapper, MappedLayerStream
from kvrelay.mappers.ridge import RidgeMapper
from kvrelay.models import ModelShape
from kvrelay.routes import Route

SCORE = SamplingParams(max_output_tokens=0, temperature=0.0)
GENERATE = SamplingParams(max_output_tokens=4, temperature=0.0)
LONG = SamplingParams(max_output_tokens=150, temperature=0.0)
MAPPERS = {"m": HashMapper(3), "other": HashMapper(4)}
PROMPT = random_prompt(300, seed=3)


def _runners(**settings: Any) -> tuple[FakeRunner, FakeRunner]:
    return FakeRunner(1, **settings), FakeRunner(2, **settings)


def _relay(source: FakeRunner | None, target: FakeRunner | None) -> Any:
    return relay.Relay(source, target, MAPPERS if target is not None else {})


def _transfer(length: int | None = None, prompt: list[int] = PROMPT, **settings: Any) -> Any:
    return Ticket(prompt, Route.TRANSFER, GENERATE, mapper="m", transfer_length=length, **settings)


def _few_shot(route: Route, subjects: int = 2, questions: int = 4) -> list[Any]:
    tickets: list[Any] = []
    for subject in range(subjects):
        header = random_prompt(300 + 17 * subject, seed=100 + subject)
        for question in range(questions):
            context = header + random_prompt(
                40 + 13 * question, seed=1000 + 10 * subject + question
            )
            for option in range(4):
                answer = random_prompt(
                    1 + option % 3, seed=5000 + 100 * subject + 4 * question + option
                )
                targets = [[]] * len(context) + [[token] for token in answer]
                extra: dict[str, Any] = {}
                if route == Route.TRANSFER:
                    extra = {"mapper": "m", "transfer_length": len(context) - 1}
                tickets.append(Ticket(context + answer, route, SCORE, targets=targets, **extra))
    return tickets


def _check(tickets: list[Any], source: FakeRunner | None, target: FakeRunner) -> None:
    for ticket in tickets:
        assert ticket.lease is not None
        assert ticket.lease.done
        mapper = MAPPERS.get(ticket.mapper)
        assert correct(ticket, source, target, mapper), (ticket.route, ticket.transfer_length)


def _cached(tickets: list[Any]) -> list[int]:
    return [ticket.lease.cached_tokens for ticket in tickets]


def _run(run: Any, batches: list[list[Any]]) -> None:
    for batch in batches:
        for ticket in batch:
            run.submit(ticket)
        run.run()


def _online(run: Any, batches: list[list[Any]]) -> None:
    for batch in batches:
        for ticket in batch:
            run.submit(ticket)
            run.step()
        while run.busy:
            run.step()


RUNS: list[Callable[[Any, list[list[Any]]], None]] = [_run, _online]


@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize("together", [True, False])
def test_transfers_restore_mapped_pages_from_other_lengths(
    run: Callable[[Any, list[list[Any]]], None], together: bool
) -> None:
    source, target = _runners()
    tickets = [_transfer(length) for length in (100, 150, 200, 250, 290)]
    with _relay(source, target) as started:
        run(started, [tickets] if together else [[ticket] for ticket in tickets])
    _check(tickets, source, target)
    assert _cached(tickets) == [0, 0, 64, 128, 192]
    pair = [_transfer(150), _transfer(290)]
    with _relay(source, target) as started:
        run(started, [pair])
    _check(pair, source, target)
    assert _cached(pair) == [0, 0]


@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize("lengths", [(150, 290), (290, 150), (290, 150, 290, 150, 200)])
def test_transfers_never_restore_another_lengths_computed_pages(
    run: Callable[[Any, list[list[Any]]], None], lengths: tuple[int, ...]
) -> None:
    source, target = _runners()
    tickets = [_transfer(length) for length in lengths]
    with _relay(source, target) as started:
        run(started, [[ticket] for ticket in tickets])
    _check(tickets, source, target)
    for index, ticket in enumerate(tickets):
        cached = ticket.lease.cached_tokens
        if ticket.transfer_length not in lengths[:index]:
            assert cached <= ticket.transfer_length, (lengths, _cached(tickets))
        else:
            assert cached == (len(PROMPT) - 1) // PAGE_TOKENS * PAGE_TOKENS


@pytest.mark.parametrize("run", RUNS)
def test_namespaces_keep_routes_mappers_and_alignments_apart(
    run: Callable[[Any, list[list[Any]]], None],
) -> None:
    source, target = _runners()
    length = 200
    head = TokenAlignment(tuple(PROMPT[:length]), length, 1, tuple(range(1, length)))
    shifted = TokenAlignment(tuple(PROMPT[1 : length + 1]), length, 0, tuple(range(length)))

    def tickets() -> list[Any]:
        return [
            Ticket(PROMPT, Route.SOURCE, GENERATE),
            Ticket(PROMPT, Route.TARGET, GENERATE),
            _transfer(length),
            Ticket(PROMPT, Route.TRANSFER, GENERATE, mapper="other", transfer_length=length),
            _transfer(length, aligned=head),
            _transfer(length, aligned=shifted),
        ]

    first, again = tickets(), tickets()
    with _relay(source, target) as started:
        run(started, [first, again])
    _check(first + again, source, target)
    assert _cached(first)[1:] == [0] * (len(first) - 1)
    whole = (len(PROMPT) - 1) // PAGE_TOKENS * PAGE_TOKENS
    assert _cached(again) == [whole] * len(again)


def test_carried_caches() -> None:
    source, target = _runners()
    carried = source.own_kv(PROMPT[:200])
    tickets = [_transfer(200, carried=carried), _transfer(200, carried=carried)]
    with _relay(None, target) as started:
        _run(started, [[ticket] for ticket in tickets])
    for ticket in tickets:
        assert correct(ticket, source, target, MAPPERS["m"], carried)
        assert ticket.mapped
        assert ticket.carried is None
    assert _cached(tickets) == [0, 256]


def test_carried_caches_are_mapped_before_their_tickets_finish() -> None:
    source, target = _runners()
    one = SamplingParams(max_output_tokens=1, temperature=0.0)
    tickets = [
        Ticket(PROMPT, Route.TRANSFER, one, mapper="m", carried=source.own_kv(PROMPT[:-1]))
        for _ in range(2)
    ]
    with _relay(None, target) as started:
        for ticket in tickets:
            started.submit(ticket)
        while started.busy:
            for ticket in started.step():
                assert not ticket.lease.done or ticket.mapped
    for ticket in tickets:
        assert correct(ticket, source, target, MAPPERS["m"], source.own_kv(PROMPT[:-1]))


def test_deferred_carried_caches_load_under_capture_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    import kvrelay.engine.relay as relay_mod
    from kvrelay.kvcache import SequenceKV

    source, target = _runners()
    monkeypatch.setattr(relay_mod, "CAPTURE_TOKENS", 250)

    class _CountingDeferredKV:
        def __init__(self, prompt: list[int]) -> None:
            self._prompt = prompt
            self.tokens = len(prompt)
            self.kv_shape = source.model.shape.kv_shape
            self.loads = 0
            self.devices: list[torch.device] = []

        def load(self, device: torch.device) -> SequenceKV:
            self.loads += 1
            self.devices.append(device)
            return source.own_kv(self._prompt)

    prompt_a = PROMPT[:210]
    prompt_b = [(t + 1) % source.model.shape.vocab for t in PROMPT[:210]]
    oversized_prompt = PROMPT[:280]
    deferred_a = _CountingDeferredKV(prompt_a[:200])
    deferred_b = _CountingDeferredKV(prompt_b[:200])
    deferred_big = _CountingDeferredKV(oversized_prompt[:270])

    raw = source.own_kv(prompt_a[:10])
    separate = SequenceKV(raw.keys, raw.keys.clone())
    aliased = SequenceKV.from_features(raw.keys)
    assert separate.nbytes == 2 * aliased.nbytes

    tickets = [
        Ticket(
            prompt_a, Route.TRANSFER, GENERATE, mapper="m", transfer_length=200, carried=deferred_a
        ),
        Ticket(
            prompt_a, Route.TRANSFER, GENERATE, mapper="m", transfer_length=200, carried=deferred_a
        ),
        Ticket(
            prompt_b, Route.TRANSFER, GENERATE, mapper="m", transfer_length=200, carried=deferred_b
        ),
        Ticket(
            oversized_prompt,
            Route.TRANSFER,
            GENERATE,
            mapper="m",
            transfer_length=270,
            carried=deferred_big,
        ),
    ]
    peak_held = 0
    with _relay(None, target) as started:
        for ticket in tickets:
            started.submit(ticket)
        assert (deferred_a.loads, deferred_b.loads, deferred_big.loads) == (0, 0, 0)
        while started.busy:
            started.step()
            peak_held = max(peak_held, started._held_capture_tokens)  # pyright: ignore[reportPrivateUsage]
    assert peak_held <= 270
    assert (deferred_a.loads, deferred_b.loads, deferred_big.loads) == (1, 1, 1)
    assert deferred_a.devices == [target.device]
    assert deferred_b.devices == [target.device]
    assert deferred_big.devices == [target.device]
    for ticket, expected_kv in zip(
        tickets,
        [
            source.own_kv(prompt_a[:200]),
            source.own_kv(prompt_a[:200]),
            source.own_kv(prompt_b[:200]),
            source.own_kv(oversized_prompt[:270]),
        ],
        strict=True,
    ):
        assert correct(ticket, source, target, MAPPERS["m"], expected_kv)
        assert ticket.mapped
        assert ticket.carried is None


def test_exports() -> None:
    source, _ = _runners()
    with _relay(source, None) as started:
        exports = [started.export(PROMPT, length) for length in (100, 300)]
        while started.busy:
            started.step()
    for export in exports:
        assert export.exported is not None
        values = export.exported.keys[0, :, 0, 0].tolist()
        assert values == source.extend([], PROMPT[: export.export_length])


def test_few_shot_shares_prefixes_online_and_offline() -> None:
    restored: dict[str, dict[Route, int]] = {}
    scores: dict[str, list[Any]] = {}
    for name in ("run", "step"):
        source, target = _runners()
        tickets = [t for route in Route for t in _few_shot(route)]
        with _relay(source, target) as started:
            if name == "run":
                _run(started, [tickets])
            else:
                for start in range(0, len(tickets), 3):
                    for ticket in tickets[start : start + 3]:
                        started.submit(ticket)
                    started.step()
                while started.busy:
                    started.step()
        _check(tickets, source, target)
        restored[name] = {
            route: sum(t.lease.cached_tokens for t in tickets if t.route == route)
            for route in Route
        }
        scores[name] = [fake_scores(t) for t in tickets]
        assert source.held == 0
    assert scores["run"] == scores["step"]
    headers = sum((300 + 17 * subject) // PAGE_TOKENS * PAGE_TOKENS for subject in range(2))
    for counts in restored.values():
        for route in Route:
            assert counts[route] >= headers * (4 * 4 - 1), counts


class _Watched:
    def __init__(self, engine: Any, runner: FakeRunner, leases: list[tuple[Any, int, int]]) -> None:
        self.engine, self.runner, self.leases = engine, runner, leases

    def __getattr__(self, name: str) -> Any:
        return getattr(self.engine, name)

    def _unprefilled(self, lease: Any, prompt: int, injected_prefix: int) -> int:
        done = self.runner.computed.get(lease.request_id, 0) + self.runner.injected.get(
            lease.request_id, 0
        )
        if done >= prompt - lease.cached_tokens:
            return 0
        return relay._prefill_cost(prompt, lease.cached_tokens, injected_prefix)  # pyright: ignore[reportPrivateUsage]

    def submit(self, prompt: list[int], **settings: Any) -> Any:
        live = [(lease, n, inj) for lease, n, inj in self.leases if not lease.done]
        lease = self.engine.submit(prompt, **settings)
        injected_prefix = int(settings.get("injected_prefix", 0))
        self.leases.append((lease, len(prompt), injected_prefix))
        runner = self.runner
        pending = sum(self._unprefilled(lease, n, inj) for lease, n, inj in live)
        if pending:
            budget = relay.INFLIGHT_STEPS * runner.prefill_chunk_size
            cost = relay._prefill_cost(len(prompt), lease.cached_tokens, injected_prefix)  # pyright: ignore[reportPrivateUsage]
            assert pending + cost <= budget
        return lease


def test_budgets_bound_submissions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(relay, "CAPTURE_TOKENS", 700)
    source, target = _runners(pages=24, chunk_tokens=128)
    tickets = [
        *_few_shot(Route.TRANSFER, subjects=2, questions=3),
        *[
            _transfer(length, random_prompt(260, seed=seed))
            for seed in range(6)
            for length in (90, 200)
        ],
        *[Ticket(random_prompt(150, seed=50 + i), Route.TARGET, GENERATE) for i in range(8)],
        *[Ticket(random_prompt(40, seed=70 + i), Route.TARGET, LONG) for i in range(10)],
    ]
    held: list[int] = []
    with _relay(source, target) as started:
        sides = started._sides  # pyright: ignore[reportPrivateUsage]
        for route, runner in ((Route.SOURCE, source), (Route.TARGET, target)):
            sides[route].engine = _Watched(sides[route].engine, runner, [])
        for ticket in tickets:
            started.submit(ticket)
        started.run(lambda: held.append(source.held))
    _check(tickets, source, target)
    largest = max(t.prefix_length for t in tickets if t.route == Route.TRANSFER)
    assert largest < max(held) <= 700
    assert source.held == 0


def test_retracted_transfers_free_their_captures_once(monkeypatch: pytest.MonkeyPatch) -> None:
    source, target = _runners(pages=16, chunk_tokens=128)
    tickets = [
        Ticket(
            random_prompt(200, seed=seed), Route.TRANSFER, LONG, mapper="m", transfer_length=length
        )
        for seed in range(4)
        for length in (90, 150)
    ]
    with _relay(source, target) as started:
        for ticket in tickets:
            started.submit(ticket)
        started.run()
        metrics = started.metrics()
    _check(tickets, source, target)
    assert target.retractions > 0
    assert started.retractions == source.retractions + target.retractions
    resin_count = 0
    for side in Route.SOURCE, Route.TARGET:
        resin_count += metrics[side].requests["retracted_requests"]
    assert started.retractions <= resin_count
    assert source.held == 0


@pytest.mark.parametrize("length", [127, 128, 129, 192])
@pytest.mark.parametrize("scored", [False, True])
def test_lanes_predict_what_resin_restores(length: int, scored: bool) -> None:
    _, target = _runners()
    prompt = random_prompt(length + 3, seed=4)
    targets = [[]] * length + [[token] for token in prompt[length:]]
    first = Ticket(prompt[:length], Route.TARGET, GENERATE)
    second = Ticket(prompt, Route.TARGET, SCORE, targets=targets) if scored else _copy(first)
    with _relay(None, target) as started:
        _run(started, [[first], [second]])
    _check([first, second], None, target)
    lane = relay.PrefixLane(Route.TARGET, "native")
    requests = [relay.ScheduledRequest(ticket) for ticket in (first, second)]
    for request in requests:
        lane.push(request)
    assert second.lease is not None
    assert second.lease.cached_tokens == requests[1].shared_prefix


def _copy(ticket: Any) -> Any:
    return Ticket(ticket.prompt, ticket.route, ticket.sampling)


def test_relay_lets_go_of_exports() -> None:
    source, _ = _runners()
    with _relay(source, None) as started:
        export = started.export(PROMPT, 100)
        while started.busy:
            started.step()
        assert export.exported is not None
        cache = weakref.ref(export.exported)
        del export
        gc.collect()
        assert cache() is None


def test_clearing_the_prefix_cache_resets_the_lanes() -> None:
    source, target = _runners()
    tickets = [_transfer(200), Ticket(PROMPT, Route.TARGET, GENERATE)]
    with _relay(source, target) as started:
        _run(started, [tickets])
        started.clear_prefix_cache()
        lanes = started._lanes  # pyright: ignore[reportPrivateUsage]
        assert all(not lane.recent_by_namespace for lane in lanes)
        again = [_transfer(200), Ticket(PROMPT, Route.TARGET, GENERATE)]
        _run(started, [again])
    _check(tickets + again, source, target)
    assert _cached(again) == [0, 0]


def test_scores_need_targets() -> None:
    _, target = _runners()
    sampling = SamplingParams(max_output_tokens=1, temperature=0.0, prompt_logprobs=True)
    ticket = Ticket(PROMPT, Route.TARGET, sampling)
    with _relay(None, target) as started:
        _run(started, [[ticket]])
    assert ticket.lease is not None
    assert ticket.lease.prompt_logprobs is not None
    with pytest.raises(RuntimeError, match="no target scores"):
        ticket.score(1)


def test_cache_salt_isolates_repeated_prompts() -> None:
    _, target = _runners()
    first = Ticket(PROMPT, Route.TARGET, GENERATE, cache_salt="req-0")
    second = Ticket(PROMPT, Route.TARGET, GENERATE, cache_salt="req-1")
    with _relay(None, target) as started:
        _run(started, [[first], [second]])
    assert _cached([first, second]) == [0, 0]


def test_cache_salt_separates_concurrent_lanes_and_colocated_exports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import kvrelay.engine.relay as relay_mod

    source, target = _runners()
    salts = ["s-0", "s-1"]
    natives = [Ticket(PROMPT, Route.TARGET, GENERATE, cache_salt=salt) for salt in salts]
    with _relay(None, target) as started:
        for ticket in natives:
            started.submit(ticket)
        started.step()
        lane = started._native_lane  # pyright: ignore[reportPrivateUsage]
        assert all(ticket.lease is not None for ticket in natives)
        assert not lane.waiting
        while started.busy:
            started.step()
    assert _cached(natives) == [0, 0]

    transfers = [
        Ticket(PROMPT, Route.TRANSFER, GENERATE, mapper="m", cache_salt=salt) for salt in salts
    ]
    export_salts: list[str | None] = []
    orig_export = relay_mod._export_ticket  # pyright: ignore[reportPrivateUsage]

    def track_export(prompt: list[int], length: int, cache_salt: str | None = None) -> Ticket:
        export_salts.append(cache_salt)
        return orig_export(prompt, length, cache_salt)

    monkeypatch.setattr(relay_mod, "_export_ticket", track_export)
    with _relay(source, target) as started:
        _run(started, [transfers])
    assert export_salts == salts
    assert _cached(transfers) == [0, 0]


def test_queued_carried_loads_do_not_stall_when_active_group_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Two carried groups of 200 tokens exceed CAPTURE_TOKENS=300, so group 2 waits in
    # `_pending_carried` until group 1 completes and releases its capture budget.
    monkeypatch.setattr(relay, "CAPTURE_TOKENS", 300)
    source, target = _runners(pages=24, chunk_tokens=256)
    prompts = [random_prompt(205, seed=10 + i) for i in range(2)]
    carried = [source.own_kv(prompt[:200]) for prompt in prompts]
    tickets = [
        Ticket(
            prompt,
            Route.TRANSFER,
            SamplingParams(max_output_tokens=1, temperature=0.0),
            mapper="m",
            transfer_length=200,
            carried=cache,
        )
        for prompt, cache in zip(prompts, carried, strict=True)
    ]
    with _relay(None, target) as started:
        for ticket in tickets:
            started.submit(ticket)
        started.run()
    assert all(ticket.lease is not None and ticket.lease.done for ticket in tickets)
    assert all(len(ticket.tokens) == 1 for ticket in tickets)


def test_prompt_logprobs_start_restores_prefix_and_scores_suffix() -> None:
    _, target = _runners(pages=32, chunk_tokens=128)
    prompt = random_prompt(160, seed=31)
    draft = [3, 4, 5, 6]
    warm = Ticket(prompt, Route.TARGET, SamplingParams(max_output_tokens=1, temperature=0.0))
    verify = Ticket(
        prompt + draft,
        Route.TARGET,
        SamplingParams(
            max_output_tokens=1,
            temperature=0.0,
            prompt_logprobs=True,
            prompt_top_logprobs=2,
        ),
        prompt_logprobs_start=len(prompt),
    )
    with _relay(None, target) as started:
        _run(started, [[warm], [verify]])
    assert verify.lease is not None
    assert verify.lease.cached_tokens == 128
    scores = verify.lease.prompt_logprobs
    assert scores is not None
    assert len(scores) == len(prompt) + len(draft)
    assert all(item is None for item in scores[: len(prompt)])
    assert all(item is not None and len(item.top_logprobs) == 2 for item in scores[len(prompt) :])
    assert len(verify.tokens) == 1


def test_cancel_queued_and_active_tickets_releases_state() -> None:
    source, target = _runners(pages=32, chunk_tokens=128)
    prompt = random_prompt(140, seed=42)
    queued = Ticket(prompt, Route.TARGET, LONG)
    running = Ticket(prompt, Route.TARGET, LONG)
    dependent = Ticket([*prompt, 9, 10], Route.TARGET, GENERATE)
    with _relay(source, target) as started:
        started.submit(queued)
        assert started.cancel(queued)
        assert queued.done
        assert not started.cancel(queued)

        started.submit(running)
        started.submit(dependent)
        started.step()
        assert started.cancel(running)
        started.run()
    assert dependent.done
    assert len(dependent.tokens) == GENERATE.max_output_tokens
    assert not started.busy


class _FitMapper:
    def __init__(self, shapes: tuple[ModelShape, ModelShape]) -> None:
        self._shapes = shapes

    @property
    def shapes(self) -> tuple[ModelShape, ModelShape]:
        return self._shapes

    def prepare(
        self,
        sources: Sequence[SequenceKV],
        indices: Sequence[Tensor],
        positions: Sequence[Tensor],
        *,
        ranges: Sequence[tuple[int, int] | None] | None = None,
    ) -> MappedLayerStream:
        raise AssertionError("checks never map")


def _feed_run(
    monkeypatch: pytest.MonkeyPatch, pages: int, tickets: list[Ticket]
) -> tuple[Relay, FakeEngine]:
    engine = FakeEngine()
    monkeypatch.setattr(relay, "Engine", lambda *_, **__: engine)
    run = Relay(
        None, FakeRunner(2, pages=pages, chunk_tokens=128, max_batch_size=32), {"m": HashMapper(3)}
    )
    run._enqueue_tickets(tickets)  # pyright: ignore[reportPrivateUsage]
    return run, engine


def _prefill_all(run: Relay) -> None:
    side = run._sides[Route.TARGET]  # pyright: ignore[reportPrivateUsage]
    for req in list(side.active.values()):
        run._mark_prefilled(side, req)  # pyright: ignore[reportPrivateUsage]


def _zeros_kv(layers: int, tokens: int, dim: int = 1) -> SequenceKV:
    k = torch.zeros(layers, tokens, 1, dim)
    return SequenceKV.from_features(k)


def test_relay_validation_checks() -> None:
    one = SamplingParams(max_output_tokens=1, temperature=0.0)
    prompt = random_prompt(100)
    long_p = random_prompt(300)
    features = ModelShape.features(layers=4, width=8, vocab=VOCAB)

    with Relay(
        FakeRunner(1), FakeRunner(2, chunk_tokens=128, max_batch_size=64), {"ridge": HashMapper(3)}
    ) as r:
        bad_cases: list[tuple[Ticket, str]] = [
            (
                Ticket(
                    prompt,
                    route,
                    one,
                    targets=[[]] * 99,
                    mapper="ridge" if route == Route.TRANSFER else None,
                ),
                "target rows",
            )
            for route in Route
        ] + [
            (
                Ticket(prompt, Route.TARGET, one, targets=[[prompt[0]]] + [[]] * 99),
                "first prompt position",
            ),
            (
                Ticket(
                    prompt,
                    Route.TARGET,
                    SamplingParams(max_output_tokens=0, prompt_logprobs=True),
                    targets=[[]] * 99 + [[prompt[-1]]],
                ),
                "only score its targets",
            ),
            (
                Ticket(
                    prompt,
                    Route.TARGET,
                    SamplingParams(max_output_tokens=1, top_logprobs=TOP_LOGPROBS + 1),
                ),
                "top logprobs",
            ),
            (
                Ticket(
                    prompt,
                    Route.TARGET,
                    SamplingParams(max_output_tokens=1, prompt_top_logprobs=TOP_LOGPROBS + 1),
                ),
                "top logprobs",
            ),
            (
                Ticket(
                    long_p,
                    Route.TRANSFER,
                    one,
                    mapper="ridge",
                    transfer_length=200,
                    aligned=TokenAlignment(tuple(long_p[:200]), 200, 129, tuple(range(129, 200))),
                ),
                "head exceeds",
            ),
            (
                Ticket(prompt[:20], Route.TARGET, SamplingParams(max_output_tokens=None)),
                "max_output_tokens",
            ),
            (
                Ticket(
                    prompt[:20],
                    Route.TRANSFER,
                    one,
                    mapper="ridge",
                    aligned=TokenAlignment(tuple(prompt[:20]), 5, 0, tuple(range(19))),
                ),
                "captured",
            ),
        ]
        for ticket, msg in bad_cases:
            with pytest.raises(ValueError, match=msg):
                r.check(ticket)

        r.check(
            Ticket(
                prompt, Route.TARGET, SamplingParams(max_output_tokens=1, top_logprobs=TOP_LOGPROBS)
            )
        )
        r.check(
            Ticket(
                long_p,
                Route.TRANSFER,
                one,
                mapper="ridge",
                transfer_length=200,
                aligned=TokenAlignment(tuple(long_p[:200]), 200, 128, tuple(range(128, 200))),
            )
        )
        r.check(
            Ticket(
                prompt[:20], Route.TARGET, SamplingParams(max_output_tokens=0, prompt_logprobs=True)
            )
        )
        once = Ticket(prompt, Route.TARGET, one)
        r.submit(once)
        with pytest.raises(ValueError, match="already submitted"):
            r.submit(once)
        r.run()
        with pytest.raises(ValueError, match="already submitted"):
            r.submit(once)

    target = FakeRunner(2, chunk_tokens=128, max_batch_size=64)
    mappers: dict[str, KVMapper] = {
        "ridge": HashMapper(3),
        "fit": _FitMapper((features, target.model.shape)),
    }
    with Relay(None, target, mappers) as r:
        for mapper, good, bad in (
            ("fit", _zeros_kv(4, 99, 8), _zeros_kv(4, 99, 7)),
            ("ridge", _zeros_kv(1, 99), _zeros_kv(2, 99)),
        ):
            r.check(Ticket(prompt, Route.TRANSFER, one, mapper=mapper, carried=good))
            with pytest.raises(ValueError, match="carried cache has"):
                r.check(Ticket(prompt, Route.TRANSFER, one, mapper=mapper, carried=bad))
        with pytest.raises(ValueError, match="no source"):
            r.export(prompt, 99)
        with pytest.raises(ValueError, match="must cover"):
            r.submit(Ticket(prompt, Route.TRANSFER, one, mapper="ridge", carried=_zeros_kv(1, 50)))

    with Relay(FakeRunner(1), None) as r:
        for length in (0, 101):
            with pytest.raises(ValueError, match="part of its prompt"):
                r.export(prompt, length)
        with pytest.raises(ValueError, match="token ids"):
            r.export([-1, *prompt], 50)
        assert not r.busy

    source, target2 = FakeRunner(1), FakeRunner(2)
    other = replace(target2.model.shape, layers=target2.model.shape.layers + 1)
    w, b = torch.zeros(other.layers, 1, 1), torch.zeros(other.layers, 1)
    bad_mapper = RidgeMapper(
        source.model.shape, other, torch.zeros(other.layers, 1, dtype=torch.long), w, b, w, b
    )
    for fn, msg in (
        (lambda: Relay(source, target2, {"ridge": bad_mapper}), "another model pair"),
        (lambda: Relay(source, source, {}), "separate runners"),
        (lambda: Relay(None, None, {}), "a source or a target"),
    ):
        with pytest.raises(ValueError, match=msg):
            fn()


def test_feed_budgets_fairness_and_head_of_line(monkeypatch: pytest.MonkeyPatch) -> None:
    tickets = [
        Ticket([i, *range(1000, 1099)], Route.TARGET, SCORE, targets=[[]] * 99 + [[7]])
        for i in range(5)
    ]
    run, engine = _feed_run(monkeypatch, 1000, tickets)
    assert run._admit_from_lane(run._native_lane) == 2  # pyright: ignore[reportPrivateUsage]
    assert run._admit_from_lane(run._native_lane) == 0  # pyright: ignore[reportPrivateUsage]
    engine.leases[0].done = True
    run._reap_completed(run._sides[Route.TARGET])  # pyright: ignore[reportPrivateUsage]
    assert 0 not in run._sides[Route.TARGET].active
    assert run._admit_from_lane(run._native_lane) == 1  # pyright: ignore[reportPrivateUsage]
    for lease in engine.leases:
        lease.done = True
    run._reap_completed(run._sides[Route.TARGET])  # pyright: ignore[reportPrivateUsage]
    assert run._admit_from_lane(run._native_lane) == 2  # pyright: ignore[reportPrivateUsage]

    run_long, _ = _feed_run(
        monkeypatch,
        1000,
        [Ticket(list(range(1, 1000)), Route.TARGET, SCORE, targets=[[]] * 998 + [[7]])],
    )
    assert run_long._admit_from_lane(run_long._native_lane) == 1  # pyright: ignore[reportPrivateUsage]
    assert run_long._admit_from_lane(run_long._source_lane) == 0  # pyright: ignore[reportPrivateUsage]

    gen = SamplingParams(max_output_tokens=256, temperature=0.0)
    run_gen, _ = _feed_run(
        monkeypatch, 10, [Ticket([i, *range(1000, 1099)], Route.TARGET, gen) for i in range(5)]
    )
    assert run_gen._admit_from_lane(run_gen._native_lane) == 2  # pyright: ignore[reportPrivateUsage]
    _prefill_all(run_gen)
    assert run_gen._admit_from_lane(run_gen._native_lane) == 2  # pyright: ignore[reportPrivateUsage]

    one = SamplingParams(max_output_tokens=1)
    natives = [Ticket([i, *range(200, 299)], Route.TARGET, one) for i in range(40)]
    transfers = [
        Ticket(
            [300 + i, *range(100, 199)], Route.TRANSFER, one, mapper="m", carried=_zeros_kv(1, 99)
        )
        for i in range(2)
    ]
    run_fair, _ = _feed_run(monkeypatch, 1000, natives + transfers)
    for _ in range(2):
        run_fair._advance()  # pyright: ignore[reportPrivateUsage]
        _prefill_all(run_fair)
    assert all(t.lease is not None for t in transfers)
    assert len(run_fair._native_lane.ready) > 30  # pyright: ignore[reportPrivateUsage]

    # Effective prefill cost of 8000 injected + 1 computed is 251 tokens (> remaining budget 156).
    long_tr = Ticket(
        [500, *range(100, 8100)], Route.TRANSFER, one, mapper="m", carried=_zeros_kv(1, 8000)
    )
    run_hol, _ = _feed_run(
        monkeypatch,
        1000,
        [Ticket([i, *range(200, 299)], Route.TARGET, one) for i in range(40)] + [long_tr],
    )
    side = run_hol._sides[Route.TARGET]  # pyright: ignore[reportPrivateUsage]
    run_hol._advance()  # pyright: ignore[reportPrivateUsage]
    assert long_tr.lease is None
    run_hol._mark_prefilled(side, next(iter(side.active.values())))  # pyright: ignore[reportPrivateUsage]
    assert side.pending_prefill == 100
    before = len(run_hol._native_lane.ready)  # pyright: ignore[reportPrivateUsage]
    run_hol._advance()  # pyright: ignore[reportPrivateUsage]
    assert len(run_hol._native_lane.ready) == before  # pyright: ignore[reportPrivateUsage]
    _prefill_all(run_hol)
    run_hol._advance()  # pyright: ignore[reportPrivateUsage]
    assert long_tr.lease is not None


def test_retraction_warnings_and_overlap_reap(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(relay, "RETRACTION_WINDOW", 2)
    caplog.set_level(logging.WARNING, logger=relay.__name__)
    run, engine = _feed_run(monkeypatch, 1000, [])
    target = run._sides[Route.TARGET].runner  # pyright: ignore[reportPrivateUsage]
    assert isinstance(target, FakeRunner)
    target.retractions += 2
    for _ in range(2):
        run.step()
    assert run.retractions == 2
    assert len(caplog.records) == 1
    assert "retracted 2 running requests while 0 requests finished" in caplog.messages[0]

    target.retractions += 1
    for i in range(10):
        run.submit(Ticket([i + 1, 2, 3], Route.TARGET, SCORE, targets=[[], [], [7]]))
    run.step()
    for lease in engine.leases:
        lease.done = True
    run.step()
    assert len(caplog.records) == 1
    target.retractions += 2
    for _ in range(2):
        run.step()
    assert len(caplog.records) == 2

    class _OverlapEngine(FakeEngine):
        def __init__(self) -> None:
            super().__init__()
            self.deferred: list[Any] = []
            self.step_calls = 0

        @property
        def overlap_stats(self) -> tuple[int, int]:
            return (3, 2)

        def has_work(self) -> bool:
            return bool(self.deferred) or any(not lease.done for lease in self.leases)

        def cancel(self, request: Any, /) -> bool:
            request.done = True
            self.leases[1].done = True
            self.deferred.append(SimpleNamespace(request_id=1, token_id=99, finished=True))
            return True

        def step(self) -> list[Any]:
            self.step_calls += 1
            if self.step_calls == 1:
                return [
                    SimpleNamespace(request_id=0, token_id=10, finished=False),
                    SimpleNamespace(request_id=1, token_id=20, finished=False),
                ]
            events, self.deferred = self.deferred, []
            return events

    ov = _OverlapEngine()
    monkeypatch.setattr(relay, "Engine", lambda *_, **__: ov)
    r_ov = Relay(None, FakeRunner(2, pages=100, chunk_tokens=128, max_batch_size=32), {})
    assert r_ov.runtime_stats()[Route.TARGET]["overlap"] == {"enqueues": 3, "continuations": 2}
    a = Ticket([1, 2, 3], Route.TARGET, SamplingParams(max_output_tokens=2), stop=lambda _: True)
    b = Ticket([4, 5, 6], Route.TARGET, SamplingParams(max_output_tokens=2))
    r_ov.submit(a)
    r_ov.submit(b)
    r_ov.run()
    assert a.tokens == [10]
    assert b.tokens == [20, 99]


def test_lazy_cancel_releases_capture_budget_before_stall_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(relay, "CAPTURE_TOKENS", 8)
    target = FakeRunner(2, pages=64, chunk_tokens=128, max_batch_size=32)
    r = Relay(None, target, {"m": HashMapper(3)})
    # Two carried transfers sharing a prefix; T0 holds the full capture budget, T1 waits in
    # _pending_carried behind an owner so cancelling T0 while waiting behind the owner must
    # free the budget before _advance checks for stalls.
    owner = Ticket([1, 2, 3, 4, 5, 6, 7, 8, 9], Route.TARGET, SamplingParams(max_output_tokens=2))
    t0 = Ticket(
        [1, 2, 3, 4, 5, 6, 7, 8, 10],
        Route.TRANSFER,
        SamplingParams(max_output_tokens=2),
        mapper="m",
        carried=_zeros_kv(1, 8),
    )
    t1 = Ticket(
        [20, 21, 22, 23, 24, 25, 26, 27, 28],
        Route.TRANSFER,
        SamplingParams(max_output_tokens=2),
        mapper="m",
        carried=_zeros_kv(1, 8),
    )
    r.submit(owner)
    r.submit(t0)
    r.submit(t1)
    r.step()
    assert r.cancel(t0)
    r.run()
    assert owner.done
    assert t1.done
    assert t1.mapped


def test_sibling_cancel_does_not_clear_live_ticket_mapped() -> None:
    source = FakeRunner(2, pages=64, chunk_tokens=128, max_batch_size=32)
    target = FakeRunner(2, pages=64, chunk_tokens=128, max_batch_size=32)
    r = Relay(source, target, {"m": HashMapper(3)})
    live = Ticket([1, 2, 3, 4, 5], Route.TRANSFER, SamplingParams(max_output_tokens=3), mapper="m")
    cancelled = Ticket(
        [1, 2, 3, 4, 6], Route.TRANSFER, SamplingParams(max_output_tokens=3), mapper="m"
    )
    r.submit(live)
    r.submit(cancelled)
    # Step until live has injected, then cancel sibling before it finishes.
    while not live.mapped and not live.done:
        r.step()
    r.cancel(cancelled)
    r.run()
    assert live.done
    assert live.mapped


# The hook sees each distinct captured source prompt once, with its whole cache, before mapping.
def test_source_cache_hook_sees_each_captured_prompt_once() -> None:
    source, target = _runners()
    run = _relay(source, target)
    seen: list[tuple[tuple[int, ...], int]] = []
    run.on_source_cache = lambda prompt, kv: seen.append((prompt, kv.tokens))
    tickets = [_transfer(100), _transfer(100), _transfer(200)]
    _run(run, [tickets])
    _check(tickets, source, target)
    assert sorted(seen) == [(tuple(PROMPT[:100]), 100), (tuple(PROMPT[:200]), 200)]
