# Runs lm-eval benchmarks across source, target, and transfer routes in one shared Relay run.
# The first route executes all configured routes and caches results so the source prefills once.

import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from lm_eval import evaluator as lm_eval_evaluator
from lm_eval import utils as lm_eval_utils
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.task import ConfigurableTask
from lm_eval.evaluator import simple_evaluate
from lm_eval.models.utils import (
    handle_stop_sequences,
    normalize_gen_kwargs,
    postprocess_generated_text,
)
from lm_eval.tasks import TaskManager
from resin import SamplingParams

from kvrelay.engine.relay import Relay, Ticket
from kvrelay.evaluation.records import Record, json_hash
from kvrelay.evaluation.stops import StopStrings
from kvrelay.evaluation.suite import Benchmark, Metric
from kvrelay.routes import Route
from kvrelay.text import ModelText, chat_text, native_tokens, transfer_alignment

if TYPE_CHECKING:
    from jinja2 import Template


# Monkeypatch lm-eval to cache compiled Jinja templates (it otherwise recompiles per document).
@lru_cache(maxsize=256)
def _compiled(template: str) -> "Template":
    return lm_eval_utils.env.from_string(template)


def _apply_template(template: str, doc: dict[str, Any]) -> str:
    return _compiled(template).render(**doc)


lm_eval_utils.apply_template = _apply_template

# Silence lm-eval's git commit lookup, which prints errors in repo-less containers like Modal.
lm_eval_evaluator.get_git_commit_hash = lambda: None


@dataclass(frozen=True, slots=True)
class PromptTrace:
    prompt_tokens: int
    prompt_hash: str
    source_hash: str | None
    transferred: int
    generated_tokens: list[int] | None = None


# `transferred` includes target opening tokens (`TokenAlignment.head`) before the mapped prefix.
def _trace(ticket: Ticket, generative: bool) -> PromptTrace:
    prompt_tokens = len(ticket.prompt) if generative else _first_scored(ticket)
    tokens = list(ticket.tokens) if generative else None
    if ticket.route is not Route.TRANSFER:
        return PromptTrace(prompt_tokens, json_hash(ticket.prompt), None, 0, tokens)
    assert ticket.transfer_length is not None
    return PromptTrace(
        prompt_tokens,
        json_hash(ticket.prompt),
        json_hash(list(_source_prompt(ticket))),
        ticket.transfer_length,
        tokens,
    )


def _source_prompt(ticket: Ticket) -> tuple[int, ...]:
    aligned = ticket.aligned
    if aligned is None:
        assert ticket.transfer_length is not None
        return tuple(ticket.prompt[: ticket.transfer_length])
    return aligned.source[: aligned.ncaptured_tokens]


def _key(arguments: Sequence[Any]) -> object:
    context, extra = arguments
    return (context, extra if isinstance(extra, str) else json.dumps(extra, sort_keys=True))


@dataclass(frozen=True)
class ScoreRequest:
    context: str
    continuation: str

    @property
    def stripped(self) -> str:
        return self.context.rstrip()

    def ids(self, text: ModelText, cache: dict[str, list[int]]) -> tuple[list[int], list[int]]:
        return text.prompt_pair(self.context, self.continuation, cache)

    # Scoring position i reads hidden state i-1, so every route computes the context's last token.
    def ticket(
        self, route: Route, text: ModelText, ids: tuple[list[int], list[int]], **extra: Any
    ) -> Ticket:
        context_ids, continuation = ids
        targets = [[] for _ in context_ids] + [[token] for token in continuation]
        sampling = SamplingParams(max_output_tokens=0, temperature=0.0)
        return Ticket(context_ids + continuation, route, sampling, targets=targets, **extra)

    # lm-eval's `is_greedy` flag is unused by our tasks, so report False.
    def answer(self, text: ModelText, ticket: Ticket) -> tuple[float, bool]:
        return ticket.score(_first_scored(ticket)), False


@dataclass(frozen=True)
class GenerateRequest:
    context: str
    until: str | list[str] | None
    new_tokens: int

    @staticmethod
    def of(context: str, kwargs: dict[str, Any]) -> "GenerateRequest":
        gen_kwargs = cast(dict[str, Any], normalize_gen_kwargs(kwargs))
        if gen_kwargs.get("do_sample"):
            raise NotImplementedError("only greedy generation is supported")
        return GenerateRequest(context, gen_kwargs.get("until"), gen_kwargs["max_gen_toks"])

    @property
    def stripped(self) -> str:
        return self.context

    def ids(self, text: ModelText, cache: dict[str, list[int]]) -> tuple[list[int], list[int]]:
        return text.prompt(self.context, cache), []

    # Copy `until` because `handle_stop_sequences` appends `eos` in place.
    def stops(self, text: ModelText) -> list[str]:
        until = list(self.until) if isinstance(self.until, list) else self.until
        return handle_stop_sequences(until, eos=text.eot_text)

    def ticket(
        self, route: Route, text: ModelText, ids: tuple[list[int], list[int]], **extra: Any
    ) -> Ticket:
        context_ids, continuation = ids
        sampling = SamplingParams(
            max_output_tokens=self.new_tokens, temperature=0.0, stop_token_ids=text.eos_ids
        )
        stop = StopStrings(text.tokenizer, tuple(self.stops(text)))
        return Ticket(context_ids + continuation, route, sampling, stop=stop, **extra)

    def answer(self, text: ModelText, ticket: Ticket) -> str:
        generated = text.decode(ticket.tokens)
        return postprocess_generated_text(generated, self.stops(text), think_end_token=None)


type BenchmarkRequest = ScoreRequest | GenerateRequest


# Runs all configured routes for each request in one shared Relay pass and caches answers for
# the other RouteLM adapters. When `relay` is None, dry-runs with tokenizers only to collect
# transfer source prompts into `collected`.
class MultiRouteRunner:
    def __init__(
        self,
        relay: Relay | None,
        source: ModelText,
        target: ModelText,
        mapper: str | None,
        *,
        routes: Collection[Route] = tuple(Route),
        chat: bool = False,
        native_from: str | None = None,
        collected: set[tuple[int, ...]] | None = None,
    ) -> None:
        if (relay is None) == (collected is None):
            raise ValueError("runs collect source prompts exactly when they have no relay")
        if Route.TRANSFER in routes and mapper is None:
            raise ValueError("the transfer route needs a mapper")
        self.relay, self.mapper = relay, mapper
        self.text = {Route.SOURCE: source, Route.TARGET: target, Route.TRANSFER: target}
        self.aligns = not source.tokens_match(target)
        self.collected = collected
        self.chat, self.native_from = chat, native_from
        self.routes = frozenset(routes)
        self._answers: dict[Route, dict[object, tuple[Any, PromptTrace]]] = {r: {} for r in Route}
        self._prompts: dict[ModelText, dict[str, list[int]]] = {source: {}, target: {}}
        if self.relay is not None:
            self.relay.clear_prefix_cache()

    def _run_requests[R](
        self,
        route: Route,
        raw: Sequence[tuple[Any, ...]],
        build: Callable[..., BenchmarkRequest],
        empty: R,
    ) -> list[R]:
        keys = [_key(request) for request in raw]
        keyed = {key: build(*request) for key, request in zip(keys, raw, strict=True)}
        self._answer_requests(route, keyed, empty)
        return [self._answers[route][key][0] for key in keys]

    def loglikelihood(
        self, route: Route, requests: list[tuple[str, str]]
    ) -> list[tuple[float, bool]]:
        return self._run_requests(route, requests, ScoreRequest, (0.0, False))

    def generate(self, route: Route, requests: list[tuple[str, dict[str, Any]]]) -> list[str]:
        return self._run_requests(route, requests, GenerateRequest.of, "")

    def trace(self, route: Route, arguments: Sequence[Any]) -> PromptTrace:
        return self._answers[route][_key(arguments)][1]

    def _tickets(self, request: BenchmarkRequest) -> dict[Route, Ticket]:
        target = self.text[Route.TARGET]
        prefilled = 0
        if Route.TRANSFER in self.routes:
            target_ids = request.ids(target, self._prompts[target])[0]
            required = native_tokens(
                target, request.stripped, target_ids, self.chat, self.native_from
            )
            prefilled = len(target_ids) - required
        transfer = prefilled > 0
        aligned = None
        source = self.text[Route.SOURCE]
        # Encode source only to share prefill with SOURCE (captured sources may lack templates).
        native_source = None
        if transfer and self.aligns:
            if Route.SOURCE in self.routes:
                context_ids, continuation = request.ids(source, self._prompts[source])
                native_source = context_ids + continuation
            aligned = transfer_alignment(source, target, request.stripped, native_source, prefilled)
            transfer = aligned is not None
        native_routes = {Route.SOURCE, Route.TARGET} & self.routes
        if Route.TRANSFER in self.routes and not transfer:
            native_routes.add(Route.TARGET)
        tickets = {route: self._ticket(request, route) for route in native_routes}
        if transfer:
            ticket = self._ticket(
                request,
                Route.TRANSFER,
                mapper=self.mapper,
                transfer_length=prefilled,
                aligned=aligned,
            )
            tickets[Route.TRANSFER] = ticket
        return tickets

    def _ticket(self, request: BenchmarkRequest, route: Route, **extra: Any) -> Ticket:
        text = self.text[route]
        return request.ticket(route, text, request.ids(text, self._prompts[text]), **extra)

    def _answer_requests(
        self, route: Route, requests: Mapping[object, BenchmarkRequest], placeholder: object
    ) -> None:
        pending = [
            (key, self._tickets(request), request)
            for key, request in requests.items()
            if key not in self._answers[route]
        ]
        if not pending:
            return
        if self.relay is None:
            assert self.collected is not None
            for key, tickets, _ in pending:
                if (transfer := tickets.get(Route.TRANSFER)) is not None:
                    self.collected.add(_source_prompt(transfer))
                for answer_route in self.routes:
                    self._answers[answer_route][key] = placeholder, PromptTrace(0, "", None, 0)
            return
        for _, tickets, _ in pending:
            for ticket in tickets.values():
                self.relay.submit(ticket)
        self.relay.run()
        for key, tickets, request in pending:
            for answer_route in self.routes:
                # Fallback transfers reuse TARGET's ticket (`source_hash=None`).
                ticket = tickets[answer_route] if answer_route in tickets else tickets[Route.TARGET]
                answer = request.answer(self.text[ticket.route], ticket)
                self._answers[answer_route][key] = (
                    answer,
                    _trace(ticket, isinstance(request, GenerateRequest)),
                )


class RouteLM(LM):
    def __init__(self, runs: MultiRouteRunner, route: Route) -> None:
        super().__init__()
        self.runs, self.route = runs, route
        self.text = runs.text[route]

    @property
    def tokenizer_name(self) -> str:
        return self.text.name.replace("/", "__")

    # Return model-neutral `chat_text` so each route renders with its own template.
    def apply_chat_template(
        self, chat_history: list[dict[str, str]], add_generation_prompt: bool = True
    ) -> str:
        return chat_text(chat_history, add_generation_prompt)

    def loglikelihood(
        self, requests: list[Instance], disable_tqdm: bool = False
    ) -> list[tuple[float, bool]]:
        args = [cast(tuple[str, str], request.args) for request in requests]
        return self.runs.loglikelihood(self.route, args)

    def loglikelihood_rolling(self, requests: Any, disable_tqdm: bool = False) -> list[float]:
        raise NotImplementedError("rolling loglikelihood isn't supported")

    def generate_until(self, requests: list[Instance], disable_tqdm: bool = False) -> list[str]:
        args = [cast(tuple[str, dict[str, Any]], request.args) for request in requests]
        return self.runs.generate(self.route, args)


def run_benchmark(
    relay: Relay | None,
    source: ModelText,
    target: ModelText,
    mapper: str | None,
    benchmark: Benchmark,
    routes: Collection[Route],
    *,
    collected: set[tuple[int, ...]] | None = None,
) -> dict[Route, list[Record]]:
    if not routes:
        raise ValueError("no routes to run")
    tasks = cast(dict[str, ConfigurableTask], task_manager().load([benchmark.task])["tasks"])
    for name, task in tasks.items():
        if task.OUTPUT_TYPE not in ("multiple_choice", "generate_until"):
            raise ValueError(f"{name} is {task.OUTPUT_TYPE}, which isn't supported")
        if (task.OUTPUT_TYPE == "generate_until") != benchmark.metric.generative:
            raise ValueError(f"{name} is {task.OUTPUT_TYPE}, which {benchmark.metric} doesn't fit")
    runs = MultiRouteRunner(
        relay,
        source,
        target,
        mapper,
        routes=routes,
        chat=benchmark.chat,
        native_from=benchmark.native_from,
        collected=collected,
    )
    lms = {route: RouteLM(runs, route) for route in routes}
    try:
        results = {route: _evaluate(lm, benchmark, tasks) for route, lm in lms.items()}
    finally:
        if relay is not None:
            relay.clear_prefix_cache()
    questions = [[record.question_id for record in recs] for recs in results.values()]
    if any(ids != questions[0] for ids in questions):
        raise RuntimeError(f"{benchmark.task}: routes saw different questions")
    return results


def _evaluate(
    lm: RouteLM, benchmark: Benchmark, tasks: dict[str, ConfigurableTask]
) -> list[Record]:
    samples = logged_samples(lm, benchmark, tasks)
    records: list[Record] = []
    for name, task in tasks.items():
        for sample in samples[name]:
            if sample["filter"] == benchmark.filter:
                records.append(_record(lm, benchmark, name, task, sample))
    if not records:
        raise ValueError(f"{benchmark.task} has no samples with filter {benchmark.filter!r}")
    return records


# lm-eval's logged samples per subtask under the benchmark's settings, one per filter. Any LM
# drives it: one that answers nothing still logs every question's requests.
def logged_samples(
    lm: LM, benchmark: Benchmark, tasks: dict[str, ConfigurableTask]
) -> dict[str, list[dict[str, Any]]]:
    gen_kwargs: dict[str, str | float | int] | None = None
    if benchmark.max_gen_toks is not None:
        gen_kwargs = {"max_gen_toks": benchmark.max_gen_toks}
    output = simple_evaluate(
        model=lm,
        tasks=list(tasks.values()),
        num_fewshot=benchmark.num_fewshot,
        limit=benchmark.limit,
        bootstrap_iters=0,
        log_samples=True,
        gen_kwargs=gen_kwargs,
        apply_chat_template=benchmark.chat,
        task_manager=task_manager(),
    )
    if output is None:
        raise RuntimeError("lm-eval returned no output")
    return cast(dict[str, list[dict[str, Any]]], output.get("samples"))


def _record(
    lm: RouteLM, benchmark: Benchmark, name: str, task: ConfigurableTask, sample: dict[str, Any]
) -> Record:
    responses = sample["filtered_resps"]
    score = float(sample[benchmark.metric])
    answer: int | None = None
    choice_logprobs: list[float] | None = None
    response: str | None = None
    generation: str | None = None
    if benchmark.metric.generative:
        response = responses[0]
        generation = sample["resps"][0][0]
    else:
        choices = task.doc_to_choice(sample["doc"])
        choice_logprobs = [float(logprob) for logprob, _ in responses]
        answer = _answer(choice_logprobs, choices, benchmark.metric)
        # Verify our argmax matches lm-eval's score (non-int/non-choice targets go unchecked).
        gold = sample["target"]
        if isinstance(gold, str) and gold in choices:
            gold = choices.index(gold)
        if isinstance(gold, int) and (answer == gold) != bool(score):
            raise RuntimeError(f"{name} {sample['doc_id']}: answer disagrees with lm-eval")
    traces = [lm.runs.trace(lm.route, arguments) for arguments in sample["arguments"]]
    return Record(
        subtask=name,
        question=sample["doc_id"],
        question_id=question_id(sample["arguments"]),
        prompt_tokens=max(t.prompt_tokens for t in traces),
        prompt_token_hashes=[t.prompt_hash for t in traces],
        source_token_hashes=[t.source_hash for t in traces],
        transferred_tokens=[t.transferred for t in traces],
        score=score,
        answer=answer,
        choice_logprobs=choice_logprobs,
        response=response,
        generation=generation,
        generated_tokens=traces[0].generated_tokens if benchmark.metric.generative else None,
        native_fallback=lm.route is Route.TRANSFER and any(t.source_hash is None for t in traces),
    )


def _first_scored(ticket: Ticket) -> int:
    assert ticket.targets is not None
    for position, row in enumerate(ticket.targets):
        if row:
            return position
    raise ValueError("the ticket scores no position")


# Hash only string request args (contexts/continuations), omitting gen_kwargs dicts.
def question_id(arguments: list[tuple[Any, ...]]) -> str:
    return json_hash([[arg for arg in args if isinstance(arg, str)] for args in arguments])


# Match lm-eval's np.argmax behavior (first-tie wins, NaN wins over numbers).
def _answer(scores: list[float], choices: list[str], metric: Metric) -> int:
    if metric is Metric.ACC_NORM:
        scores = [score / len(choice) for score, choice in zip(scores, choices, strict=True)]
    return int(np.argmax(scores))


# Cached once per process because indexing lm-eval task YAMLs takes seconds.
@cache
def task_manager() -> TaskManager:
    return TaskManager(include_path=str(Path(__file__).parent / "tasks"))
