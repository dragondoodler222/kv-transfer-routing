from collections.abc import Callable

import pytest
import torch
from lm_eval import utils as lm_eval_utils
from lm_eval.api.task import ConfigurableTask

from helpers import VOCAB, Reference, clear_prompts, id_tokenizer, random_prompt, reference_greedy
from kvrelay.alignment import TokenAlignment
from kvrelay.cluster.frontend import transfer_request
from kvrelay.cluster.messages import Sampling
from kvrelay.engine.relay import Relay, Ticket
from kvrelay.evaluation import benchmarks
from kvrelay.evaluation.benchmarks import (
    GenerateRequest,
    MultiRouteRunner,
    PromptTrace,
    RouteLM,
    _record,  # pyright: ignore[reportPrivateUsage]
)
from kvrelay.evaluation.records import json_hash
from kvrelay.evaluation.stops import StopStrings
from kvrelay.evaluation.suite import Benchmark, Metric
from kvrelay.routes import Route
from kvrelay.text import ModelText, chat_text, native_tokens, transfer_alignment


class _Tokenizer:
    def __init__(self, pieces: list[str]) -> None:
        self.pieces = pieces
        self.eos_token_id = 0

    def __len__(self) -> int:
        return len(self.pieces)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [0] * len(text)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self.pieces[i] for i in ids)

    def batch_decode(self, rows: list[list[int]]) -> list[str]:
        return [self.decode(row) for row in rows]


PIECES = ["<eos>", "a", "\n", "Q", ":", "Q:", " b"]


def test_stop_strings_find_split_and_whole_stops() -> None:
    stop = StopStrings(_Tokenizer(PIECES), ("\nQ:",))
    assert stop([1, 2, 3, 4])
    assert stop([1, 2, 5])
    assert not stop([1, 2, 3, 6])
    assert not stop([1, 3, 4])
    assert stop.triggers == frozenset({4, 5})


# Non-ASCII stop strings can complete on partial-byte tokens, so triggers stay None.
def test_stop_strings_without_triggers_check_every_token() -> None:
    stop = StopStrings(_Tokenizer([*PIECES, "\u00e9"]), ("\u00e9",))
    assert stop.triggers is None
    assert stop([1, 7])


def _text(ids: list[int]) -> str:
    return " ".join(map(str, ids))


def _request(context: list[int], continuation: list[int]) -> tuple[str, str]:
    return _text(context), " " + _text(continuation)


@pytest.fixture
def runs(relay: Relay) -> MultiRouteRunner:
    text = ModelText(id_tokenizer(), [0])
    return MultiRouteRunner(relay, text, text, "identity")


@pytest.mark.gpu
def test_routes_score_alike(runs: MultiRouteRunner) -> None:
    context = random_prompt(150)
    requests = [_request(context, random_prompt(3, seed)) for seed in range(2, 6)]
    requests.append(_request(context[:1], random_prompt(3, 9)))
    scores = {route: runs.loglikelihood(route, requests) for route in Route}
    target = torch.tensor([s for s, _ in scores[Route.TARGET]])
    for route in (Route.SOURCE, Route.TRANSFER):
        got = torch.tensor([s for s, _ in scores[route]])
        torch.testing.assert_close(got, target, atol=0.05, rtol=0.01)
    assert scores[Route.TRANSFER][-1] == scores[Route.TARGET][-1]
    for request in requests:
        ids = runs.text[Route.TARGET].prompt_pair(*request)
        native = PromptTrace(len(ids[0]), json_hash(ids[0] + ids[1]), None, 0)
        assert runs.trace(Route.SOURCE, request) == runs.trace(Route.TARGET, request) == native
        mapped = len(ids[0]) - 1
        transfer = (
            PromptTrace(len(ids[0]), native.prompt_hash, json_hash(ids[0][:mapped]), mapped)
            if mapped
            else native
        )
        assert runs.trace(Route.TRANSFER, request) == transfer


@pytest.mark.gpu
def test_routes_generate_alike(runs: MultiRouteRunner, reference: Reference) -> None:
    prompt = clear_prompts(reference, 150, count=1, new_tokens=10)[0]
    expected_tokens = reference_greedy(reference, prompt, 10)
    expected = _text(expected_tokens)
    request = (_text(prompt), {"until": ["\n\n"], "max_gen_toks": 10})
    for route in Route:
        assert runs.generate(route, [request]) == [expected]
        assert runs.trace(route, request).generated_tokens == expected_tokens


def _completed(relay: Relay) -> dict[Route, int]:
    metrics = relay.metrics()
    return {side: m.requests["completed_requests"] for side, m in metrics.items() if m is not None}


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("routes", "completed"),
    [
        ((Route.SOURCE,), {Route.SOURCE: 5, Route.TARGET: 0}),
        ((Route.TARGET,), {Route.SOURCE: 0, Route.TARGET: 5}),
        ((Route.TRANSFER,), {Route.SOURCE: 1, Route.TARGET: 5}),
    ],
)
def test_routes_run_alone(
    runs: MultiRouteRunner, relay: Relay, routes: tuple[Route, ...], completed: dict[Route, int]
) -> None:
    context = random_prompt(150)
    batch = [_request(context, random_prompt(3, seed)) for seed in range(2, 6)]
    batch.append(_request(context[:1], random_prompt(3, 9)))
    together = {route: runs.loglikelihood(route, batch) for route in Route}
    text = runs.text[Route.TARGET]
    isolated = MultiRouteRunner(relay, text, text, "identity", routes=routes)
    before = _completed(relay)
    for route in routes:
        alone = torch.tensor([s for s, _ in isolated.loglikelihood(route, batch)])
        expected = torch.tensor([s for s, _ in together[route]])
        torch.testing.assert_close(alone, expected, atol=0.05, rtol=0.01)
    after = _completed(relay)
    assert {side: after[side] - before[side] for side in after} == completed


def test_transfer_aligns_differing_tokenizers() -> None:
    source, target = ModelText(id_tokenizer(), [0]), ModelText(id_tokenizer(bos=True), [0])
    context_ids, continuation = target.prompt_pair("5 7 9", " 11")
    assert context_ids + continuation == [VOCAB + 1, 5, 7, 9, 11]
    native = [5, 7, 9, 11]
    aligned = transfer_alignment(source, target, "5 7 9", native, len(context_ids) - 1)
    assert aligned == TokenAlignment((5, 7, 9, 11), 2, 1, (0, 1))


def test_handoff_transfers_a_prefix() -> None:
    source, target = ModelText(id_tokenizer(), [0]), ModelText(id_tokenizer(bos=True), [0])
    runs = MultiRouteRunner(
        None, source, target, "identity", routes=[Route.TRANSFER], native_from="9", collected=set()
    )
    request = GenerateRequest("5 7 9 11 13", None, 1)
    tickets = runs._tickets(request)  # pyright: ignore[reportPrivateUsage]
    ticket = tickets[Route.TRANSFER]
    assert ticket.transfer_length == 6 - 3
    assert ticket.aligned is not None
    assert ticket.aligned.ncaptured_tokens == 2


def test_handoff_inside_a_token_goes_to_the_target() -> None:
    text = ModelText(id_tokenizer(), [0])
    context = "5 7 91 3"
    ids = text.prompt(context)
    assert native_tokens(text, context, ids, False, "1 3") == 2
    assert native_tokens(text, context, ids, False, "7") == 3
    opened = ModelText(id_tokenizer(bos=True), [0])
    assert native_tokens(opened, context, opened.prompt(context), False, "5") == 5


CHAT_TEMPLATE = (
    "{% for m in messages %}500 {{ m['content'] }} 501 {% endfor %}"
    "{% if add_generation_prompt %}502{% if not enable_thinking %} 503{% endif %}{% endif %}"
)


def _chat_model(bos: bool) -> ModelText:
    tokenizer = id_tokenizer(bos=bos)
    tokenizer.chat_template = CHAT_TEMPLATE
    return ModelText(tokenizer, [VOCAB])


def _benchmark_transfer(
    source: ModelText, target: ModelText, context: str
) -> tuple[list[int], int | None, TokenAlignment | None]:
    runs = MultiRouteRunner(
        None, source, target, "identity", routes=[Route.TRANSFER], chat=True, collected=set()
    )
    tickets = runs._tickets(GenerateRequest(context, None, 1))  # pyright: ignore[reportPrivateUsage]
    ticket = tickets[Route.TRANSFER]
    return ticket.prompt, ticket.transfer_length, ticket.aligned


def test_serving_transfers_chats_as_benchmarks_do() -> None:
    source, target = _chat_model(bos=False), _chat_model(bos=True)
    context = chat_text([{"role": "user", "content": "5 7 9"}])
    request = transfer_request("transfer", source, target, context, Sampling(1))
    assert request.prompt == [VOCAB + 1, 500, 5, 7, 9, 501, 502, 503]
    assert request.aligned == TokenAlignment((5, 7, 9), 3, 2, (0, 1, 2))
    assert _benchmark_transfer(source, target, context) == (request.prompt, 5, request.aligned)
    turns = [
        {"role": "user", "content": "5 7"},
        {"role": "assistant", "content": "9"},
        {"role": "user", "content": "11"},
    ]
    request = transfer_request("transfer", source, target, chat_text(turns), Sampling(1))
    assert request.aligned is not None
    assert request.aligned.head == 2
    assert request.aligned.source == (5, 7, 501, 500, 9, 501, 500, 11)
    assert request.aligned.length == len(request.prompt) - 3
    assert "thinking" not in chat_text(turns)
    for thinking, suffix in ((False, 3), (True, 2)):
        context = chat_text(turns, thinking=thinking)
        request = transfer_request("transfer", target, target, context, Sampling(1))
        transferred = len(request.prompt) - suffix
        assert request.aligned == TokenAlignment.identity(request.prompt, transferred)
        assert _benchmark_transfer(target, target, context) == (request.prompt, transferred, None)


def test_runs_without_a_relay_or_mapper() -> None:
    text = ModelText(id_tokenizer(), [0])
    with pytest.raises(ValueError, match="no relay"):
        MultiRouteRunner(None, text, text, "identity")
    MultiRouteRunner(_Batches(), text, text, None, routes=(Route.SOURCE, Route.TARGET))
    MultiRouteRunner(_Batches(), text, text, None, routes=())
    with pytest.raises(ValueError, match="needs a mapper"):
        MultiRouteRunner(_Batches(), text, text, None, routes=(Route.TRANSFER,))


def test_lm_eval_template_cache() -> None:
    assert lm_eval_utils.apply_template is benchmarks._apply_template  # pyright: ignore[reportPrivateUsage]
    mmlu = (
        "{{question.strip()}}\nA. {{choices[0]}}\nB. {{choices[1]}}\n"
        "C. {{choices[2]}}\nD. {{choices[3]}}\nAnswer:"
    )
    doc = {"question": " What is 2 + 2? ", "choices": ["3", "4", "5", "22"]}
    assert lm_eval_utils.apply_template(mmlu, doc) == lm_eval_utils.env.from_string(mmlu).render(
        **doc
    )
    assert (
        lm_eval_utils.apply_template("{{ text | regex_replace('a+', 'b') }}", {"text": "caat"})
        == "cbt"
    )
    limit = benchmarks._compiled.cache_info().maxsize  # pyright: ignore[reportPrivateUsage]
    assert limit is not None
    for i in range(limit + 10):
        lm_eval_utils.apply_template(f"{{{{ x }}}} {i}", {"x": 1})
    assert benchmarks._compiled.cache_info().currsize <= limit  # pyright: ignore[reportPrivateUsage]


class _WholeWords(_Tokenizer):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [0]


def test_stop_strings_look_back_over_every_byte() -> None:
    pieces = [*PIECES, "u", "e", "s", "t", "i", "o", "n"]
    stop = StopStrings(_WholeWords(pieces), ("Question:",))
    assert stop([1, 3, 7, 8, 9, 10, 11, 12, 13, 4])
    assert stop.lookback == len("Question:")
    empty = StopStrings(_Tokenizer(PIECES), ())
    assert not empty([1, 2, 3, 4])
    assert not stop([])


def test_prompts_without_a_transferable_part_answer_natively() -> None:
    text = ModelText(id_tokenizer(), [0])
    runs = MultiRouteRunner(
        None, text, text, "identity", routes=[Route.TRANSFER], native_from="5", collected=set()
    )
    tickets = runs._tickets(GenerateRequest("5 7 9", None, 1))  # pyright: ignore[reportPrivateUsage]
    assert set(tickets) == {Route.TARGET}
    runs = MultiRouteRunner(
        None, text, text, "identity", routes=[Route.TARGET], native_from="11", collected=set()
    )
    tickets = runs._tickets(GenerateRequest("5 7 9", None, 1))  # pyright: ignore[reportPrivateUsage]
    assert set(tickets) == {Route.TARGET}


def test_dry_runs_collect_transfer_source_prompts() -> None:
    text = ModelText(id_tokenizer(), [0])
    collected: set[tuple[int, ...]] = set()
    runs = MultiRouteRunner(
        None, text, text, "identity", routes=[Route.TRANSFER], collected=collected
    )
    runs.generate(Route.TRANSFER, [("5 7 9", {"until": ["\n"]})])
    assert collected == {(5, 7)}


# Subclasses Relay for runtime isinstance checks without building engines.
class _Batches(Relay):
    def __init__(self) -> None:  # pyright: ignore[reportMissingSuperCall]
        self.pending: list[Ticket] = []
        self.runs: list[list[Ticket]] = []

    def submit(self, ticket: Ticket) -> Ticket:
        self.pending.append(ticket)
        return ticket

    def run(self, progress: Callable[[], None] | None = None) -> None:
        self.runs.append(self.pending)
        self.pending = []

    def clear_prefix_cache(self) -> None:
        pass


def test_requests_submit_in_one_relay_run() -> None:
    text = ModelText(id_tokenizer(), [0])
    relay = _Batches()
    runs = MultiRouteRunner(relay, text, text, "identity", routes=[Route.TRANSFER])
    contexts = ["5 7 9 11", "5 7 9 13", "6 8 10 12", "6 8 10 14"]
    runs.generate(Route.TRANSFER, [(context, {"until": ["\n"]}) for context in contexts])
    assert [len(tickets) for tickets in relay.runs] == [4]


def test_records_flag_native_fallbacks() -> None:
    text = ModelText(id_tokenizer(), [0])
    runs = MultiRouteRunner(
        _Batches(), text, text, "identity", routes=[Route.TARGET, Route.TRANSFER]
    )
    kwargs = {"until": ["\n"]}
    requests = [("5", kwargs), ("5 7 9", kwargs)]
    benchmark = Benchmark("coqa_local", Metric.F1)
    task = ConfigurableTask.__new__(ConfigurableTask)
    flags: dict[Route, list[bool]] = {}
    for route in (Route.TARGET, Route.TRANSFER):
        runs.generate(route, requests)
        lm = RouteLM(runs, route)
        flags[route] = []
        for doc_id, request in enumerate(requests):
            sample = {
                "doc_id": doc_id,
                "arguments": [request],
                "filtered_resps": [""],
                "resps": [[""]],
                "f1": 0.0,
            }
            record = _record(lm, benchmark, "coqa_local", task, sample)
            flags[route].append(record.native_fallback)
    assert flags == {Route.TARGET: [False, False], Route.TRANSFER: [True, False]}
