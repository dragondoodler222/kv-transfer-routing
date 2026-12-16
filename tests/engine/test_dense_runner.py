import gc
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from flashinfer import BatchPrefillWithPagedKVCacheWrapper
from resin import (
    BatchPhase,
    BatchPlan,
    Engine,
    ForwardOutput,
    RequestLease,
    SamplingParams,
    SchedulerConfig,
)

from helpers import (
    CUDA,
    Reference,
    assert_within_bf16_noise,
    clear_prompts,
    expected_scores,
    greedy,
    injection,
    random_prompt,
    reference_greedy,
    score_targets,
    scored,
)
from kvrelay.engine.dense import attention
from kvrelay.engine.dense.runner import DenseRunner
from kvrelay.training.hf_models import CausalLM

pytestmark = pytest.mark.gpu


@pytest.fixture
def engine(checkpoint: Path) -> Iterator[tuple[Engine, DenseRunner]]:
    runner = DenseRunner(checkpoint, CUDA, pages=256)
    with Engine(runner, context_length=2048, prefix_cache=True) as engine:
        yield engine, runner


def _finish(engine: Engine) -> None:
    while engine.has_work():
        engine.step()


def test_prompt_scores_match_reference(
    engine: tuple[Engine, DenseRunner],
    reference: Reference,
    hf_bf16: CausalLM,
) -> None:
    prompt, positions = random_prompt(150), range(1, 150)
    request = engine[0].submit(
        prompt, sampling_params=greedy(0), prompt_target_logprobs=score_targets(prompt, positions)
    )
    _finish(engine[0])
    assert_within_bf16_noise(
        scored(request, positions), *expected_scores(reference, hf_bf16, prompt, positions)
    )


def test_greedy_decode_matches_reference(
    engine: tuple[Engine, DenseRunner], reference: Reference
) -> None:
    prompt = clear_prompts(reference, 150, count=1, new_tokens=20)[0]
    request = engine[0].submit(prompt, sampling_params=greedy(20))
    _finish(engine[0])
    assert request.take_result() == reference_greedy(reference, prompt, 20)


def test_injection_matches_native(
    engine: tuple[Engine, DenseRunner],
    reference: Reference,
    hf_bf16: CausalLM,
) -> None:
    prompt, injected = clear_prompts(reference, 160, count=1, new_tokens=10)[0], 140
    positions = range(injected + 1, 160)
    _, kv = reference(torch.tensor(prompt, device=CUDA))
    request = engine[0].submit(
        prompt,
        sampling_params=greedy(10),
        prompt_target_logprobs=score_targets(prompt, positions),
        cache_salt="injected",
        score_targets_only=True,
    )
    engine[1].inject(request.request_id, injection(kv, injected))
    _finish(engine[0])
    assert_within_bf16_noise(
        scored(request, positions), *expected_scores(reference, hf_bf16, prompt, positions)
    )
    assert request.take_result() == reference_greedy(reference, prompt, 10)


def test_injection_after_partial_prefix_hit(
    engine: tuple[Engine, DenseRunner], reference: Reference
) -> None:
    prompt, injected = clear_prompts(reference, 160, count=1, new_tokens=10)[0], 140
    _, kv = reference(torch.tensor(prompt, device=CUDA))
    results = []
    for _ in range(2):
        request = engine[0].submit(prompt, sampling_params=greedy(10), cache_salt="injected")
        engine[1].inject(request.request_id, injection(kv, injected))
        _finish(engine[0])
        results.append((request.cached_tokens, request.take_result()))
    expected = reference_greedy(reference, prompt, 10)
    assert results == [(0, expected), (128, expected)]


def test_retraction_keeps_injected_prefix(checkpoint: Path, reference: Reference) -> None:
    runner = DenseRunner(checkpoint, CUDA, pages=12)
    eager = SchedulerConfig(schedule_conservativeness=0.0)
    prompts = clear_prompts(reference, 180, count=4, new_tokens=20)
    with Engine(runner, context_length=2048, prefix_cache=True, scheduler_config=eager) as engine:
        requests = []
        for prompt in prompts:
            _, kv = reference(torch.tensor(prompt, device=CUDA))
            request = engine.submit(prompt, sampling_params=greedy(20), cache_salt="injected")
            runner.inject(request.request_id, injection(kv, 179))
            requests.append(request)
        with pytest.warns(UserWarning, match="swapping mapped prefixes to the host"):
            _finish(engine)
        metrics = engine.metrics_snapshot()
        assert metrics is not None
        assert metrics.requests["retracted_requests"] >= 1, metrics.requests
        assert metrics.runner is not None
        assert metrics.runner.forward_execution_seconds["reload"] > 0
        for prompt, request in zip(prompts, requests, strict=True):
            assert request.take_result() == reference_greedy(reference, prompt, 20)


@pytest.mark.parametrize("injected", [0, 250])
def test_prefill_across_chunks(
    checkpoint: Path, reference: Reference, hf_bf16: CausalLM, injected: int
) -> None:
    runner = DenseRunner(checkpoint, CUDA, pages=64, chunk_tokens=128)
    prompt, positions = random_prompt(300), range(injected + 1, 300)
    _, kv = reference(torch.tensor(prompt, device=CUDA))
    with Engine(runner, context_length=2048) as engine:
        request = engine.submit(
            prompt,
            sampling_params=greedy(0),
            prompt_target_logprobs=score_targets(prompt, positions),
            score_targets_only=True,
        )
        if injected:
            runner.inject(request.request_id, injection(kv, injected))
        _finish(engine)
        assert_within_bf16_noise(
            scored(request, positions), *expected_scores(reference, hf_bf16, prompt, positions)
        )


def test_reused_pages(checkpoint: Path, reference: Reference) -> None:
    runner = DenseRunner(checkpoint, CUDA, pages=3)
    prompts = clear_prompts(reference, 150, count=2, new_tokens=10)
    with Engine(runner, context_length=192) as engine:
        for prompt in prompts:
            request = engine.submit(prompt, sampling_params=greedy(10))
            _finish(engine)
            assert request.take_result() == reference_greedy(reference, prompt, 10)


def test_decode_graphs_match_eager(checkpoint: Path, reference: Reference) -> None:
    prompts = clear_prompts(reference, 61, count=10, new_tokens=10)
    results: dict[tuple[bool, int], list[list[int]]] = {}
    for cuda_graphs in (True, False):
        runner = DenseRunner(
            checkpoint,
            CUDA,
            pages=64,
            context_length=512,
            max_batch_size=16,
            cuda_graphs=cuda_graphs,
        )
        with Engine(runner, context_length=512, max_running_requests=16) as engine:
            for count in (1, 3, 10):
                requests = [engine.submit(p, sampling_params=greedy(10)) for p in prompts[:count]]
                _finish(engine)
                results[cuda_graphs, count] = [request.take_result() for request in requests]
        if cuda_graphs:
            stats = runner.cuda_graph_stats["decode"]
            assert stats["replay_count"] > 0, stats
            assert stats["eager_fallback_count"] == 0, stats["fallback_counts"]
    for count in (1, 3, 10):
        expected = [reference_greedy(reference, prompt, 10) for prompt in prompts[:count]]
        assert results[True, count] == results[False, count] == expected, count


def test_wide_prefills_are_not_graph_fallbacks(checkpoint: Path) -> None:
    runner = DenseRunner(checkpoint, CUDA, pages=64, context_length=512, max_batch_size=4)
    with Engine(runner, context_length=512, max_running_requests=4) as engine:
        engine.submit(random_prompt(20), sampling_params=greedy(3))
        _finish(engine)
    stats = runner.cuda_graph_stats["decode"]
    assert stats["replay_count"] > 0, stats
    assert stats["eager_fallback_count"] == 0, stats["fallback_counts"]


@pytest.mark.parametrize("cuda_graphs", [True, False])
@pytest.mark.parametrize("suffix", [1, 10, 40])
def test_mixed_steps_match_reference(
    checkpoint: Path,
    reference: Reference,
    suffix: int,
    cuda_graphs: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = DenseRunner(
        checkpoint,
        CUDA,
        pages=64,
        context_length=512,
        max_batch_size=16,
        cuda_graphs=cuda_graphs,
    )
    prompts = clear_prompts(reference, 130, count=3, new_tokens=12)
    _, kv = reference(torch.tensor(prompts[1], device=CUDA))
    mixed: list[bool] = []
    forward = runner.forward

    def recorded(plan: BatchPlan) -> ForwardOutput:
        decoding = plan.context_lengths >= plan.prefill_lengths
        mixed.append(plan.phase == BatchPhase.PREFILL and bool(decoding.any()))
        return forward(plan)

    monkeypatch.setattr(runner, "forward", recorded)
    requests: list[RequestLease] = []

    def first_token(request: RequestLease) -> None:
        while not any(event.request_id == request.request_id for event in engine.step()):
            pass

    with Engine(runner, context_length=512, max_running_requests=16) as engine:
        requests.append(engine.submit(prompts[0], sampling_params=greedy(12)))
        first_token(requests[0])
        requests.append(engine.submit(prompts[1], sampling_params=greedy(12), cache_salt="mapped"))
        runner.inject(requests[1].request_id, injection(kv, 130 - suffix))
        first_token(requests[1])
        requests.append(engine.submit(prompts[2], sampling_params=greedy(12)))
        _finish(engine)
        metrics = engine.metrics_snapshot()
        assert metrics is not None
        assert metrics.runner is not None
        passes = metrics.runner.cuda_graph_passes
        if cuda_graphs:
            assert passes["prefill_none"] == 0, passes
            assert passes["prefill_cuda_graph"] > 0, passes
        else:
            assert passes["prefill_cuda_graph"] == 0, passes
            assert passes["prefill_none"] > 0, passes
    for prompt, request in zip(prompts, requests, strict=True):
        assert request.take_result() == reference_greedy(reference, prompt, 12)
    assert sum(mixed) == 2, mixed
    assert runner.step_stats["mixed_steps"] == 2, runner.step_stats
    assert runner.step_stats["decode_steps"] > 0, runner.step_stats


def _run_with_logprobs(
    checkpoint: Path,
    pairs: list[tuple[list[int], SamplingParams]],
    *,
    pages: int,
    max_batch_size: int,
    cuda_graphs: bool = True,
    enable_overlap: bool = True,
    check_overlap: bool = False,
) -> tuple[list[list[int]], list[list[float]]]:
    runner = DenseRunner(
        checkpoint,
        CUDA,
        pages=pages,
        context_length=512,
        max_batch_size=max_batch_size,
        cuda_graphs=cuda_graphs,
    )
    tokens: list[list[int]] = []
    logprobs: list[list[float]] = []
    with Engine(
        runner,
        context_length=512,
        max_running_requests=max_batch_size,
        enable_overlap=enable_overlap,
    ) as engine:
        requests = [engine.submit(prompt, sampling_params=sampling) for prompt, sampling in pairs]
        scores: dict[int, list[float]] = defaultdict(list)
        while engine.has_work():
            for event in engine.step():
                if event.logprobs is not None:
                    scores[event.request_id].append(event.logprobs.logprob)
        if check_overlap:
            assert engine.overlap_stats[1] > 0, engine.overlap_stats
        tokens = [request.take_result() for request in requests]
        logprobs = [scores[request.request_id] for request in requests]
    return tokens, logprobs


# Pin eager wrapper to FA2 so Hopper FA3 rounding doesn't break bitwise match.
def test_decode_graphs_sample_like_eager(checkpoint: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fa2(*args: object, **kwargs: object) -> BatchPrefillWithPagedKVCacheWrapper:
        kwargs["backend"] = "fa2"
        return BatchPrefillWithPagedKVCacheWrapper(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(attention, "BatchPrefillWithPagedKVCacheWrapper", fa2)
    sampling = SamplingParams(max_output_tokens=8, temperature=1.0, seed=7, logprobs=True)
    pairs = [(random_prompt(61, seed), sampling) for seed in range(5)]
    graph_tokens, graph_lp = _run_with_logprobs(
        checkpoint, pairs, pages=64, max_batch_size=16, cuda_graphs=True
    )
    eager_tokens, eager_lp = _run_with_logprobs(
        checkpoint, pairs, pages=64, max_batch_size=16, cuda_graphs=False
    )
    assert graph_tokens == eager_tokens
    torch.testing.assert_close(torch.tensor(graph_lp), torch.tensor(eager_lp), atol=0, rtol=0)


def test_overlap_matches_synchronous(checkpoint: Path) -> None:
    prompts = [
        random_prompt(length, seed) for seed, length in enumerate((63, 64, 65, 127, 128, 129))
    ]
    stops = random_prompt(20, seed=99)
    settings = [
        SamplingParams(max_output_tokens=64, temperature=0.0, logprobs=True),
        SamplingParams(max_output_tokens=64, temperature=1.0, seed=3, logprobs=True),
        SamplingParams(max_output_tokens=64, temperature=0.0, stop_token_ids=stops),
    ]
    pairs = [(prompt, sampling) for sampling in settings for prompt in prompts]
    over_tokens, over_lp = _run_with_logprobs(
        checkpoint, pairs, pages=256, max_batch_size=32, enable_overlap=True, check_overlap=True
    )
    sync_tokens, sync_lp = _run_with_logprobs(
        checkpoint, pairs, pages=256, max_batch_size=32, enable_overlap=False
    )
    assert any(len(result) < 64 for result in sync_tokens[-len(prompts) :])
    assert over_tokens == sync_tokens
    for overlapped, synchronous in zip(over_lp, sync_lp, strict=True):
        torch.testing.assert_close(torch.tensor(overlapped), torch.tensor(synchronous))


def test_split_kv_graphs_match_reference(checkpoint: Path, reference: Reference) -> None:
    lengths = (63, 64, 200, 511, 1000, 1500, 1999, 2000)
    new_tokens = [64 if i % 2 else 40 for i in range(len(lengths))]
    prompts = [
        clear_prompts(reference, length, count=1, new_tokens=tokens)[0]
        for length, tokens in zip(lengths, new_tokens, strict=True)
    ]
    expected = [
        reference_greedy(reference, prompt, tokens)
        for prompt, tokens in zip(prompts, new_tokens, strict=True)
    ]
    for cuda_graphs, overlap in ((True, True), (True, False), (False, True)):
        runner = DenseRunner(
            checkpoint,
            CUDA,
            pages=256,
            context_length=2560,
            max_batch_size=16,
            cuda_graphs=cuda_graphs,
        )
        engine = Engine(
            runner, context_length=2560, max_running_requests=16, enable_overlap=overlap
        )
        with engine:
            requests = [
                engine.submit(prompt, sampling_params=greedy(tokens))
                for prompt, tokens in zip(prompts, new_tokens, strict=True)
            ]
            _finish(engine)
            assert [request.take_result() for request in requests] == expected, (
                cuda_graphs,
                overlap,
            )
            if cuda_graphs and overlap:
                assert engine.overlap_stats[1] > 0, engine.overlap_stats
        if cuda_graphs:
            stats = runner.cuda_graph_stats["decode"]
            assert stats["replay_count"] > 0, stats
            assert stats["eager_fallback_count"] == 0, stats["fallback_counts"]


def test_runner_memory_is_freed(checkpoint: Path) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    runner = DenseRunner(checkpoint, CUDA, pages=64, max_batch_size=16)
    with Engine(runner, context_length=512, max_running_requests=16) as engine:
        engine.submit(random_prompt(100), sampling_params=greedy(5))
        _finish(engine)
    del runner, engine
    gc.collect()
    torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated() == before


@pytest.mark.parametrize("cuda_graphs", [True, False])
def test_interleaved_split_and_multibatch_inject_match_reference(
    checkpoint: Path, reference: Reference, cuda_graphs: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import kvrelay.engine.dense.runner as runner_mod

    monkeypatch.setattr(runner_mod, "MAX_INJECT_BATCH_TOKENS", 64)
    long_prompts = clear_prompts(reference, 280, count=2, new_tokens=4)
    injected_prompts = clear_prompts(reference, 140, count=2, new_tokens=4)
    short_prompts = clear_prompts(reference, 24, count=2, new_tokens=4)
    expected_long = [reference_greedy(reference, prompt, 4) for prompt in long_prompts]
    expected_injected = [reference_greedy(reference, prompt, 4) for prompt in injected_prompts]
    expected_short = [reference_greedy(reference, prompt, 4) for prompt in short_prompts]
    _, kv0 = reference(torch.tensor(injected_prompts[0], device=CUDA))
    _, kv1 = reference(torch.tensor(injected_prompts[1], device=CUDA))

    runner = DenseRunner(
        checkpoint,
        CUDA,
        pages=128,
        context_length=512,
        chunk_tokens=512,
        max_batch_size=16,
        cuda_graphs=cuda_graphs,
    )
    with Engine(runner, context_length=512, max_running_requests=16) as engine:
        short_reqs = [engine.submit(prompt, sampling_params=greedy(4)) for prompt in short_prompts]
        engine.step()
        long_a = engine.submit(long_prompts[0], sampling_params=greedy(4))
        inj_a = engine.submit(injected_prompts[0], sampling_params=greedy(4), cache_salt="m-a")
        inj_b = engine.submit(injected_prompts[0], sampling_params=greedy(4), cache_salt="m-b")
        inj_c = engine.submit(injected_prompts[1], sampling_params=greedy(4), cache_salt="m-c")
        long_b = engine.submit(long_prompts[1], sampling_params=greedy(4))
        runner.inject(inj_a.request_id, injection(kv0, len(injected_prompts[0]) - 8))
        runner.inject(inj_b.request_id, injection(kv0, len(injected_prompts[0]) - 1))
        runner.inject(inj_c.request_id, injection(kv1, len(injected_prompts[1]) - 4))
        _finish(engine)
        assert [req.take_result() for req in short_reqs] == expected_short
        assert [long_a.take_result(), long_b.take_result()] == expected_long
        assert inj_a.take_result() == expected_injected[0]
        assert inj_b.take_result() == expected_injected[0]
        assert inj_c.take_result() == expected_injected[1]
        assert not runner._extra_inject_stager_keys  # pyright: ignore[reportPrivateUsage]
        assert not any(
            key.endswith("_1")
            for key in runner._stager.host_tensors  # pyright: ignore[reportPrivateUsage]
        )
