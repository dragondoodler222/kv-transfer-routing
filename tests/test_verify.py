import json
import math
import subprocess
import sys
from argparse import Namespace
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor
from transformers import PretrainedConfig, Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from experiments.serving.bench import serialize_rows, summarize, timeline_row
from helpers import downgrade_parquet, record
from kvrelay.cluster.router import Timeline
from kvrelay.evaluation.records import Record, ResultDir, RouteInfo, TaskRun
from verify import benchmarks as verify_benchmarks
from verify import serving as verify_serving
from verify.benchmarks import (
    ABLATION_MIN_DELTA,
    TOL,
    Generation,
    ablate_cache,
    check_greedy,
    frequencies,
    map_cache,
)

VERIFY = Path(__file__).resolve().parent.parent / "verify"
TARGET_PIN = "Qwen/Qwen3-32B@" + "b" * 40
SOURCE_PIN = "Qwen/Qwen3-8B@" + "a" * 40
TRANSFER_ID = {"models": f"{SOURCE_PIN},{TARGET_PIN}", "gpu": "H200"}
TARGET_ID = {"models": TARGET_PIN, "gpu": "H200"}
SOURCE_ID = {"models": SOURCE_PIN, "gpu": "H200"}


def run(*args: str | Path) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, *map(str, args)]
    return subprocess.run(command, capture_output=True, text=True, timeout=300)


def _settings(**overrides: Any) -> str:
    base: dict[str, Any] = {
        "metric": "acc_norm",
        "filter": "none",
        "num_fewshot": 0,
        "chat": False,
        "max_gen_toks": None,
        "native_from": None,
    }
    return json.dumps(base | overrides)


def _run_meta(retractions: int = 0, commit: str = "abc1234", **overrides: Any) -> TaskRun:
    return TaskRun(_settings(**overrides), commit, 1.0, retractions=retractions)


def _transferred(
    task: str,
    question: int,
    score: float = 1.0,
    *,
    prompt_tokens: int = 10,
    transferred: list[int] | None = None,
) -> Record:
    return replace(
        record(task, question, score),
        prompt_tokens=prompt_tokens,
        source_token_hashes=["s", "s"],
        transferred_tokens=[9, 9] if transferred is None else transferred,
    )


def _turned(x: list[float], b0: float, b1: float) -> list[float]:
    c0, s0, c1, s1 = math.cos(b0), math.sin(b0), math.cos(b1), math.sin(b1)
    return [
        x[0] * c0 - x[2] * s0,
        x[1] * c1 - x[3] * s1,
        x[2] * c0 + x[0] * s0,
        x[3] * c1 + x[1] * s1,
    ]


def test_standalone_mapper_and_rope_match_hf(tmp_path: Path) -> None:
    path = tmp_path / "tiny-mapper.safetensors"
    shape = {"layers": 2, "kv_heads": 1, "head_dim": 4, "rotary": True, "rope": {"theta": 10000.0}}
    target = shape | {"layers": 1, "rope": {"theta": 100.0}}
    weight = torch.zeros(1, 8, 4)
    weight[0, :4] = torch.eye(4)
    weight[0, 4:] = 2 * torch.eye(4)
    bias = torch.tensor([[1.0, 0.0, 0.0, -1.0]])
    tensors = {
        "selected": torch.tensor([[1, 0]]),
        "key_weight": weight,
        "key_bias": bias,
        "value_weight": weight.clone(),
        "value_bias": bias.clone(),
    }
    save_file(tensors, str(path), {"source": json.dumps(shape), "target": json.dumps(target)})
    a0, a1 = 2 * 1.0, 2 * 0.01
    stored = [_turned([1, 0, 0, 0], a0, a1), _turned([0, 1, 0, 0], a0, a1)]
    keys = torch.tensor(stored)[:, None, None, :].repeat(1, 3, 1, 1)
    values = torch.tensor([[1.0, 2, 3, 4], [5, 6, 7, 8]])[:, None, None, :].repeat(1, 3, 1, 1)
    src_pos, tgt_pos = torch.tensor([2, 2, 2]), torch.tensor([0, 2, 5])
    mapped_keys, mapped_values = map_cache(path, keys, values, src_pos, tgt_pos)
    for i, p in enumerate([0, 2, 5]):
        expected = torch.tensor(_turned([3, 1, 0, -1], p * 1.0, p * 0.1))
        assert torch.allclose(mapped_keys[0, i, 0], expected, atol=1e-5)
    assert torch.allclose(mapped_values[0, :, 0], torch.tensor([8.0, 10, 13, 15]).expand(3, 4))

    config = Qwen3Config(
        head_dim=128,
        num_attention_heads=32,
        hidden_size=4096,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
        max_position_embeddings=32768,
    )
    hf_inv = Qwen3RotaryEmbedding(config).inv_freq
    ours = frequencies({"theta": 1_000_000.0}, 128)
    assert torch.allclose(ours, hf_inv.float(), rtol=1e-6)


def test_benchmarks_integrity_fallbacks_coverage_and_schema(tmp_path: Path) -> None:
    task = "arc_challenge"
    target = ResultDir(tmp_path / "target", TARGET_ID, RouteInfo("native", "b", "b"))
    transfer = ResultDir(tmp_path / "transfer", TRANSFER_ID, RouteInfo("m", "a", "b"))
    target.save(task, _run_meta(retractions=1), [record(task, 0), record(task, 1)])
    transfer.save(task, _run_meta(retractions=2), [_transferred(task, 0), _transferred(task, 1)])
    arms = ["--target", tmp_path / "target", "--transfer", tmp_path / "transfer"]

    done = run(VERIFY / "benchmarks.py", *arms)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "100.0%" in done.stdout
    assert "90%/90%" in done.stdout
    assert "1/2" in done.stdout

    # Single-arm audit works too.
    single = run(VERIFY / "benchmarks.py", "--transfer", tmp_path / "transfer")
    assert single.returncode == 0, single.stdout + single.stderr

    # Fallback exceeds default --max-fallback-rate 0.0, passes when threshold raised.
    fallback = replace(record(task, 1), native_fallback=True)
    transfer.save(task, _run_meta(), [_transferred(task, 0), fallback])
    assert run(VERIFY / "benchmarks.py", *arms).returncode == 1
    relaxed = run(VERIFY / "benchmarks.py", *arms, "--max-fallback-rate", "0.5")
    assert relaxed.returncode == 0, relaxed.stdout + relaxed.stderr

    # Low transfer coverage fails default 0.5 threshold.
    low_cov = [_transferred(task, 0, transferred=[2, 2]), _transferred(task, 1, transferred=[3, 3])]
    transfer.save(task, _run_meta(), low_cov)
    low = run(VERIFY / "benchmarks.py", *arms)
    assert low.returncode == 1
    assert "median coverage" in low.stdout
    assert run(VERIFY / "benchmarks.py", *arms, "--min-transfer-fraction", "0.2").returncode == 0

    # NaN score, duplicate questions, out-of-range score, bad acc argmax, empty frame, bad fallback.
    transfer.save(task, _run_meta(), [_transferred(task, 1, float("nan")), _transferred(task, 0)])
    bad_nan = run(VERIFY / "benchmarks.py", *arms)
    assert bad_nan.returncode == 1
    assert "scores missing or NaN" in bad_nan.stdout

    transfer.save(task, _run_meta(), [_transferred(task, 0), _transferred(task, 0)])
    assert "recorded twice" in run(VERIFY / "benchmarks.py", *arms).stdout

    transfer.save(task, _run_meta(), [record(task, 0), fallback])
    assert "disagrees with source hashes" in run(VERIFY / "benchmarks.py", *arms).stdout

    transfer.save(task, _run_meta(), [])
    assert "empty record file" in run(VERIFY / "benchmarks.py", *arms).stdout

    bad_acc = replace(record("winogrande", 0), choice_logprobs=[-3.0, -1.0], answer=0)
    assert any(
        "argmax" in p
        for p in verify_benchmarks.self_checks(
            pl.DataFrame([asdict(bad_acc)]),
            "acc",
        )
    )
    notes: list[str] = []
    null_fb = pl.DataFrame(
        {"native_fallback": [False, None], "source_token_hashes": [["a"], [None]]}
    )
    verify_benchmarks.check_transfer_arm("mmlu", null_fb, 0.0, 0.5, notes)
    assert any("null values" in note for note in notes)

    # Gold consistency errors (same answer marked right & wrong; two different answers right).
    transfer.save(task, _run_meta(), [_transferred(task, 0, score=0.0), _transferred(task, 1)])
    mixed = run(VERIFY / "benchmarks.py", *arms)
    assert mixed.returncode == 1
    assert "marked correct in one arm and wrong in another" in mixed.stdout

    alt_ans = replace(_transferred(task, 0, score=1.0), answer=1)
    transfer.save(task, _run_meta(), [alt_ans, _transferred(task, 1)])
    two_golds = run(VERIFY / "benchmarks.py", *arms)
    assert two_golds.returncode == 1
    assert "two different answers are both marked correct" in two_golds.stdout

    # Out-of-bounds transferred_tokens (>= prompt_tokens) and positive choice_logprobs caught.
    inflated = [_transferred(task, 0, transferred=[10, 10]), _transferred(task, 1)]
    transfer.save(task, _run_meta(), inflated)
    bad_xfer = run(VERIFY / "benchmarks.py", *arms)
    assert bad_xfer.returncode == 1
    assert "outside (0, prompt_tokens)" in bad_xfer.stdout

    pos_lp = replace(record("winogrande", 0), choice_logprobs=[0.5, -1.0], answer=0)
    assert any(
        "positive choice_logprobs" in p
        for p in verify_benchmarks.self_checks(pl.DataFrame([asdict(pos_lp)]), "acc")
    )

    # Missing required columns refused (independent of schema_version string).
    transfer.save(task, _run_meta(), [_transferred(task, 0), _transferred(task, 1)])
    downgrade_parquet(
        tmp_path / "transfer" / f"{task}.parquet",
        b"5",
        ("native_fallback", "transferred_tokens"),
    )
    old = run(VERIFY / "benchmarks.py", *arms)
    assert old.returncode == 1
    assert "missing required columns" in old.stdout


def test_benchmarks_cross_arm_provenance_and_overlap(tmp_path: Path) -> None:
    task = "mmlu"
    base_rows = [record(task, 0), record(task, 1)]
    xfer_rows = [_transferred(task, 0), _transferred(task, 1)]

    def make_arms(
        target_id: dict[str, str] = TARGET_ID,
        transfer_id: dict[str, str] = TRANSFER_ID,
        target_run: TaskRun | None = None,
        transfer_run: TaskRun | None = None,
        t_rows: list[Record] | None = None,
        x_rows: list[Record] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        t_dir = tmp_path / "t"
        x_dir = tmp_path / "x"
        ResultDir(t_dir, target_id, RouteInfo("native", "b", "b")).save(
            task, target_run or _run_meta(metric="acc", num_fewshot=5), t_rows or base_rows
        )
        ResultDir(x_dir, transfer_id, RouteInfo("m", "a", "b")).save(
            task, transfer_run or _run_meta(metric="acc", num_fewshot=5), x_rows or xfer_rows
        )
        return run(VERIFY / "benchmarks.py", "--target", t_dir, "--transfer", x_dir)

    assert make_arms().returncode == 0

    # GPU mismatch.
    bad_gpu = make_arms(transfer_id=TRANSFER_ID | {"gpu": "B200"})
    assert bad_gpu.returncode == 1
    assert "GPU mismatch" in bad_gpu.stdout

    # Pinned target repo@sha mismatch.
    other_target = "Qwen/Qwen3-32B@" + "c" * 40
    bad_model = make_arms(transfer_id={"models": f"{SOURCE_PIN},{other_target}", "gpu": "H200"})
    assert bad_model.returncode == 1
    assert "target model mismatch" in bad_model.stdout

    # Task setting mismatch.
    bad_shot = make_arms(transfer_run=_run_meta(metric="acc", num_fewshot=0))
    assert bad_shot.returncode == 1
    assert "setting 'num_fewshot' differs" in bad_shot.stdout

    # Transfer-only native_from handoff is noted without false-failing against native target.
    handoff = make_arms(transfer_run=_run_meta(metric="acc", num_fewshot=5, native_from="Q:"))
    assert handoff.returncode == 0
    assert "native_from='Q:'" in handoff.stdout

    # question_id mismatch.
    bad_qid = make_arms(x_rows=[replace(xfer_rows[0], question_id="other"), xfer_rows[1]])
    assert bad_qid.returncode == 1
    assert "answered different questions" in bad_qid.stdout

    # Missing paired questions.
    missing_q = make_arms(x_rows=[xfer_rows[0]])
    assert missing_q.returncode == 1
    assert "1 paired of 1 transfer, 2 target" in missing_q.stdout


VOCAB = ["<eos>", "a", "b", "ab", "bc", "\n\n", "c"]
EOS = 0


class ToyDecoder:
    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        kept = [t for t in token_ids if not (skip_special_tokens and t == EOS)]
        return "".join(VOCAB[t] for t in kept)


def scripted(script: dict[tuple[int, ...], dict[int, float]]) -> Callable[[list[int]], Tensor]:
    def after(tokens: list[int]) -> Tensor:
        logprobs = torch.full((len(VOCAB),), -20.0)
        for token, value in script.get(tuple(tokens), {6: 0.0}).items():
            logprobs[token] = value
        return logprobs

    return after


def walk(
    generated: list[int], text: str, script: dict[tuple[int, ...], dict[int, float]], cap: int = 64
) -> Generation:
    stops = ["\n\n", VOCAB[EOS]]

    def cut(generation: str) -> str:
        for stop in stops:
            generation = generation.split(stop)[0]
        return generation

    return Generation(ToyDecoder(), generated, text, scripted(script), {EOS}, stops, cut, cap)


def test_greedy_exact_near_ties_disagreements_and_nan() -> None:
    script = {(): {1: 0.0}, (1,): {2: 0.0}, (1, 2): {EOS: 0.0}}
    result = check_greedy(walk([1, 2], "ab", script))
    assert (result.exact, result.within_noise, result.spread) == (True, True, 0.0)
    assert check_greedy(walk([1, 2, EOS], "ab", script)).exact
    assert check_greedy(walk([1, 2], "ab", {(): {1: 0.0}, (1,): {2: 0.0}}, cap=2)).exact
    assert not check_greedy(walk([1, 2], "ab", {(): {1: 0.0}, (1,): {2: 0.0}}, cap=3)).within_noise

    tie_script = {(): {1: 0.0}, (1,): {EOS: 0.0, 2: -0.3}, (1, 2): {EOS: 0.0}}
    result = check_greedy(walk([1, 2], "ab", tie_script))
    assert (result.exact, result.within_noise) == (False, True)
    assert result.spread == pytest.approx(0.3)
    tie_script[(1,)][2] = -(TOL + 0.1)
    assert not check_greedy(walk([1, 2], "ab", tie_script)).within_noise

    bad_script = {(): {6: 0.0, 1: -3.0}, (1,): {2: 0.0}, (1, 2): {6: 0.0}}
    bad = check_greedy(walk([1, 2], "ab", bad_script))
    assert not bad.within_noise
    assert bad.spread == pytest.approx(3.0)
    assert bad.example is not None
    assert "doesn't stop where stored" in bad.example

    nan_gen = Generation(
        ToyDecoder(),
        [1],
        "a",
        lambda _: torch.full((len(VOCAB),), float("nan")),
        {EOS},
        ["\n\n"],
        lambda s: s,
        64,
    )
    assert not check_greedy(nan_gen).within_noise


def test_corrupted_kv_ablation_pass_and_fail() -> None:
    class FakeModel:
        def __init__(self, sensitive: bool) -> None:
            self.sensitive = sensitive

        def __call__(
            self,
            input_ids: Tensor,
            *,
            past_key_values: Any = None,
            use_cache: bool = False,
            logits_to_keep: int = 1,
        ) -> Any:
            batch, seq = input_ids.shape
            logits = torch.zeros(batch, min(seq, logits_to_keep), 6)
            logits[:, :, 1] = 2.0
            if self.sensitive and past_key_values is not None:
                kv_signal = past_key_values.layers[0].keys.float().abs().mean()
                logits[:, :, 0] += 5.0 * kv_signal
            return SimpleNamespace(logits=logits)

    layers = [(torch.ones(1, 2, 4, 8), torch.ones(1, 2, 4, 8))]
    rest = [3, 4]
    sensitive_model = FakeModel(sensitive=True)
    normal = verify_benchmarks.run_with_cache(sensitive_model, layers, rest, 2, device="cpu")
    delta, flipped = ablate_cache(sensitive_model, layers, 1, rest, normal, device="cpu")
    assert delta >= ABLATION_MIN_DELTA
    assert flipped

    insensitive_model = FakeModel(sensitive=False)
    flat = verify_benchmarks.run_with_cache(insensitive_model, layers, rest, 2, device="cpu")
    zero_delta, zero_flip = ablate_cache(insensitive_model, layers, 1, rest, flat, device="cpu")
    assert zero_delta < ABLATION_MIN_DELTA
    assert not zero_flip


DENSE = PretrainedConfig.from_dict(
    {"num_hidden_layers": 2, "num_key_value_heads": 2, "head_dim": 64}
)


def _serving_run(
    *,
    route: str = "target",
    gpus: int = 4,
    n: int = 12,
    concurrency: int = 4,
    steady: bool = True,
    prompt_tokens: int = 100,
    new_tokens: int = 32,
    out_len: int = 32,
    gap: float = 0.0,
    tokens_fn: Callable[[int], list[int]] | None = None,
    keep_tokens: bool = True,
    gpu_name: str = "H200",
    models: str = TARGET_PIN,
    data: str = "format-mix",
) -> dict[str, Any]:
    timelines: list[Timeline] = []
    # Stagger arrivals/completions so active concurrency stays at `concurrency` unless `gap > 0`.
    dur = float(concurrency)
    for i in range(n):
        sent = float(i) + (gap * (i // concurrency))
        tl = Timeline(route, prompt_tokens, sent, ("w0",))
        step = dur / max(out_len, 1)
        tl.token_times = [sent + step * (k + 1) for k in range(out_len)]
        tl.tokens = (
            tokens_fn(i) if tokens_fn is not None else [10 + (i * 100 + k) for k in range(out_len)]
        )
        tl.done = sent + dur
        timelines.append(tl)
    wall = (
        sum((tl.done or 0.0) - tl.sent for tl in timelines) / concurrency
        if steady
        else (max(tl.done or 0.0 for tl in timelines) - min(tl.sent for tl in timelines))
    )
    summary = summarize(
        {route: timelines},
        {route: wall},
        {route: gpus},
        Namespace(slo_ttft=None, slo_tpot=None),
    )
    rows = (
        serialize_rows({route: timelines}, [route], sample_tokens=5)
        if keep_tokens
        else [timeline_row(tl) for tl in timelines]
    )
    return {
        "commit": "0" * 40,
        "identity": {"gpu": gpu_name, "models": models},
        "cluster": {
            "pools": {"p": {"model": "target", "gpus": gpus}},
            "routes": {route: {"decode": "p", "prefill": None}},
        },
        "workload": {
            "steady_state": steady,
            "concurrency": concurrency if steady else None,
            "rate": None if steady else 1.0,
            "new_tokens": new_tokens,
            "data": data,
        },
        "summary": summary,
        "requests": rows,
    }


def test_serving_timestamps_summary_wire_bytes_and_saturation(tmp_path: Path) -> None:
    good = _serving_run()
    good_path = tmp_path / "good.json"
    good_path.write_text(json.dumps(good))
    done = run(VERIFY / "serving.py", good_path)
    assert done.returncode == 0, done.stdout + done.stderr

    # Timestamp out of order (stage and mid-stream token_times).
    bad_ts = _serving_run()
    bad_ts["requests"][0]["stages"] = {"exported": 0.5, "fetched": 0.2}
    assert any("out-of-order" in e for e in verify_serving.check_summary(bad_ts))

    bad_tok_ts = _serving_run()
    bad_tok_ts["requests"][0]["token_times"][3] = bad_tok_ts["requests"][0]["token_times"][1] - 0.1
    assert any("non-monotonic token_times" in e for e in verify_serving.check_summary(bad_tok_ts))

    # Summary mismatch (tok/s and tok/s/GPU) and non-zero rejected flagged.
    bad_sum = _serving_run()
    bad_sum["summary"]["routes"]["target"]["output_tokens_per_second"] += 10.0
    assert any("output_tokens_per_second" in e for e in verify_serving.check_summary(bad_sum))

    bad_gpu_tps = _serving_run()
    bad_gpu_tps["summary"]["routes"]["target"]["output_tokens_per_second_per_gpu"] += 5.0
    assert any(
        "output_tokens_per_second_per_gpu" in e for e in verify_serving.check_summary(bad_gpu_tps)
    )

    rejected = _serving_run()
    rejected["requests"][0]["error"] = "oom"
    rejected["summary"]["routes"]["target"]["rejected"] = 1
    rejected["summary"]["routes"]["target"]["requests"] -= 1
    assert any("rejected/errored" in e for e in verify_serving.check_summary(rejected))

    # Wire-byte accounting.
    def row(carried: int, source: int, nbytes: int) -> dict[str, Any]:
        return {
            "prompt_tokens": 10,
            "source_tokens": source,
            "carried_tokens": carried,
            "transfer": {"peer": "p", "nbytes": nbytes, "seconds": 0.5, "wire_seconds": None},
        }

    exact = 2 * 9 * 512
    dense = verify_serving.dense_export_size(DENSE)
    assert verify_serving.carried_problem(row(9, 10, exact), dense, True) is None
    assert verify_serving.carried_problem(row(6, 10, 2 * 6 * 512), dense, True, suffix=4) is None
    assert verify_serving.carried_problem(row(9, 12, exact), dense, False) is None
    assert "moved" in str(verify_serving.carried_problem(row(9, 10, exact + 1024), dense, True))
    assert "shares the target's" in str(
        verify_serving.carried_problem(row(8, 10, 2 * 8 * 512), dense, True)
    )
    assert "carried 13 of 12" in str(
        verify_serving.carried_problem(row(13, 12, 2 * 13 * 512), dense, False)
    )

    # Steady-state starvation: requests run mostly 1 at a time when concurrency=4.
    starved = _serving_run(n=12, concurrency=4, steady=True)
    for i, r in enumerate(starved["requests"]):
        r["sent"] = float(i * 10)
        r["done"] = float(i * 10 + 1)
        r["token_times"] = [r["sent"] + 0.5] * 32
    _, sat_errs = verify_serving.check_saturation(starved)
    assert any("starvation" in e for e in sat_errs)


def test_serving_output_quality_and_legacy_json(tmp_path: Path) -> None:
    # Early EOS (degenerate short outputs).
    short = _serving_run(new_tokens=64, out_len=2)
    _, errs, _ = verify_serving.check_outputs(short)
    assert any("early termination" in e for e in errs)
    assert any("low median output length" in e for e in errs)

    # Repetition collapse (>50% repeated 1-4 token n-grams).
    repeated = _serving_run(new_tokens=32, out_len=32, tokens_fn=lambda _: [7, 8] * 16)
    _, rep_errs, _ = verify_serving.check_outputs(repeated)
    assert any("repetition collapse" in e for e in rep_errs)

    # Empty / 1-token sample flagged.
    tiny_sample = _serving_run(new_tokens=8, out_len=8, tokens_fn=lambda _: [42])
    _, tiny_errs, _ = verify_serving.check_outputs(tiny_sample)
    assert any("empty/1-token" in e for e in tiny_errs)

    # Legacy JSON without "tokens" passes with a note.
    legacy = _serving_run(keep_tokens=False)
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(json.dumps(legacy))
    done = run(VERIFY / "serving.py", legacy_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "legacy run" in done.stdout


def test_serving_cross_run_comparability(tmp_path: Path) -> None:
    base = _serving_run(route="target", gpus=4, prompt_tokens=200, out_len=64, new_tokens=64)
    cand_ok = _serving_run(
        route="transfer",
        gpus=4,
        prompt_tokens=202,
        out_len=60,
        new_tokens=64,
        models=f"{SOURCE_PIN},{TARGET_PIN}",
    )
    base_path, cand_path = tmp_path / "base.json", tmp_path / "cand.json"
    base_path.write_text(json.dumps(base))
    cand_path.write_text(json.dumps(cand_ok))
    done = run(VERIFY / "serving.py", base_path, cand_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "comparable" in done.stdout

    # Each comparability failure mode.
    bad_gpu = _serving_run(gpu_name="B200", prompt_tokens=200, out_len=64, new_tokens=64)
    assert any("GPU mismatch" in e for e in verify_serving.compare_runs(base, bad_gpu, "c"))

    bad_model = _serving_run(
        models="Qwen/Qwen3-32B@" + "c" * 40, prompt_tokens=200, out_len=64, new_tokens=64
    )
    assert any(
        "target model mismatch" in e for e in verify_serving.compare_runs(base, bad_model, "c")
    )

    bad_gpus = _serving_run(gpus=2, prompt_tokens=200, out_len=64, new_tokens=64)
    assert any("GPU count mismatch" in e for e in verify_serving.compare_runs(base, bad_gpus, "c"))

    bad_wl = _serving_run(concurrency=8, prompt_tokens=200, out_len=64, new_tokens=64)
    assert any("workload.concurrency" in e for e in verify_serving.compare_runs(base, bad_wl, "c"))

    bad_prompt = _serving_run(prompt_tokens=240, out_len=64, new_tokens=64)
    assert any("prompt median" in e for e in verify_serving.compare_runs(base, bad_prompt, "c"))

    bad_out = _serving_run(prompt_tokens=200, out_len=40, new_tokens=64)
    assert any("median output" in e for e in verify_serving.compare_runs(base, bad_out, "c"))
    assert (
        run(VERIFY / "serving.py", base_path, _write(tmp_path / "bad_out.json", bad_out)).returncode
        == 1
    )

    # Mixed-route candidate compares aggregate "mix" (not only its "target" sub-slice).
    mix_cand = _serving_run(route="target", gpus=4, prompt_tokens=200, out_len=64, new_tokens=64)
    short_xfer = [
        r | {"route": "transfer", "prompt_tokens": 500, "token_times": r["token_times"][:10]}
        for r in mix_cand["requests"][:6]
    ]
    mix_cand["requests"] = short_xfer + mix_cand["requests"][6:]
    mix_cand["summary"]["routes"]["transfer"] = dict(mix_cand["summary"]["routes"]["target"])
    mix_cand["summary"]["routes"]["mix"] = dict(mix_cand["summary"]["routes"]["target"])
    mix_errs = verify_serving.compare_runs(base, mix_cand, "mix")
    assert any("prompt mean" in e for e in mix_errs)

    # Non-mix candidate with both target and transfer still validates transfer against baseline.
    two_route = _serving_run(route="target", gpus=4, prompt_tokens=200, out_len=64, new_tokens=64)
    two_route["requests"] = two_route["requests"] + [
        r | {"route": "transfer", "prompt_tokens": 500} for r in two_route["requests"][:6]
    ]
    two_route["summary"]["routes"]["transfer"] = dict(two_route["summary"]["routes"]["target"])
    two_errs = verify_serving.compare_runs(base, two_route, "two")
    assert any("(target vs transfer)" in e and "prompt median" in e for e in two_errs)

    no_head_dim = PretrainedConfig.from_dict(
        {
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "hidden_size": 512,
            "num_attention_heads": 8,
        }
    )
    assert verify_serving.dense_export_size(no_head_dim)(16) == verify_serving.dense_export_size(
        DENSE
    )(16)


def _write(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload))
    return path
