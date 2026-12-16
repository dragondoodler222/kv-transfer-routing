# Verification

Verification has two layers. The pytest suite in `tests/` checks code at `HEAD` against Hugging Face transformers using tiny synthetic models and mock clusters (`make test` on CPU, `make test-gpu` on Modal). The standalone scripts in `verify/` audit saved benchmark parquet files and serving JSONs on disk, independent of the code that wrote them.

## Import boundary

`.importlinter` lets `verify/` import only `kvrelay.text`, `kvrelay.alignment`, `kvrelay.models`, and `kvrelay.routes`. It forbids `kvrelay.engine`, `kvrelay.mappers`, `kvrelay.cluster`, `kvrelay.evaluation`, `kvrelay.training`, optional extensions, and `experiments/`.

Because `verify/` cannot import the engine, mappers, cluster transport, or benchmark harness, `verify/benchmarks.py` implements its own fp32 linear mapping, key-norm scaling, RoPE, greedy stop checking, and Hugging Face `DynamicCache` replay. `verify/serving.py` implements its own NIXL wire-byte accounting and concurrency sweep. A bug in the serving or evaluation code cannot hide behind the same implementation during verification.

## Benchmark audits

`verify/benchmarks.py` checks saved parquet records from one or more arm directories (`--source`, `--target`, `--transfer`). Without `--replay`, it runs on CPU.

### Record integrity

Instead of trusting a hardcoded schema version number, the audit checks that each parquet file contains the columns it actually reads (`subtask`, `question`, `question_id`, `prompt_tokens`, `prompt_token_hashes`, `source_token_hashes`, `transferred_tokens`, `score`, `answer`, `choice_logprobs`, `response`, `generation`, and `native_fallback`; generative `--replay` also requires `generated_tokens`). When `--transfer` is passed alongside shared native directories without `--tasks`, the audit scopes itself to the transfer arm's tasks so unrelated legacy files in a shared native directory do not abort the run.

Within each file, the audit checks for empty tables, duplicate `(subtask, question)` rows, non-positive `prompt_tokens`, null or NaN scores, and scores outside `[0, 1]`. For multiple-choice metrics (`acc` and `acc_norm`), scores must be `0.0` or `1.0`, every `answer` must index into `choice_logprobs`, every logprob must be finite and non-positive, and `acc` answers must match `argmax(choice_logprobs)`. Across arms on multiple-choice tasks, gold consistency checks that the same `(subtask, question, answer)` is never marked right in one arm and wrong in another, and that no question marks two distinct answers right. On the transfer arm, `native_fallback` must have no nulls and must agree with whether `source_token_hashes` contains a null entry.

### Cross-arm provenance and overlap

When two or more arms are passed, `verify/benchmarks.py` reads the parquet footer metadata (`gpu`, pinned `repo@sha` entries in `models`, `run.commit`, `run.settings`, and `run.retractions`). All arms must match on GPU type, pinned target `repo@sha` (and source `repo@sha` when `--source` is given), and task settings (`metric`, `filter`, `num_fewshot`, `chat`, `max_gen_toks`). `native_from` is a transfer-only handoff boundary, so it is printed as a note on the transfer arm rather than required to match native arms. Every `(subtask, question)` must pair cleanly between `--transfer` and `--target` with matching `question_id`. Retractions per arm appear in the table, and commit or schema-version differences across arms are printed as notes.

### Fallbacks and transfer coverage

`native_fallback` marks questions where a transfer request fell back to native target prefill. That can happen legitimately only when a prompt has no tokens left before the native suffix or handoff marker, or on cross-tokenizer pairs where no source token ends inside the transferred prefix. On standard benchmarks `native_fallback` should stay at 0, so `--max-fallback-rate` defaults to `0.0` and fails on any fallback unless raised explicitly.

On non-fallback transfer rows, `transferred_tokens` must stay strictly inside `(0, prompt_tokens)` because at least one token must be computed natively to produce logits. Per-question coverage is `min(transferred_tokens) / prompt_tokens`. The table reports the min and median per task and fails if the median falls below `--min-transfer-fraction` (default `0.5`).

### Hugging Face replay and corrupted-KV ablation

Passing `--replay N` samples `N` questions per task and recomputes their answers on GPU with Hugging Face `AutoModelForCausalLM` and `DynamicCache`. It checks that the parquet file's `mapper_fit` matches the saved mapper safetensors, recomputes `question_id` and token hashes, maps the source KV in fp32 and rounds it to bf16 to match engine cache storage, and verifies multiple-choice logprobs or greedy tokens and stop rules within 0.5 nats.

On transfer arms, `--replay` also runs a corrupted-KV ablation on up to `min(3, N)` transferred questions (disable with `--no-ablation`). It zeros the mapped slice of the KV tensors in `DynamicCache`, reruns the target forward pass, and reports the max logprob shift and answer flips or top-1 mismatches. If the max shift stays under 0.1 nats across all control samples, the check fails because the target is not actually using the injected KV cache.

## Serving audits

`verify/serving.py` audits saved JSON files from `bench-serve` (`experiments/serving/bench.py`) and `bench-vllm` (`experiments/baselines/vllm/bench.py`). Passing one file runs single-run checks. Passing two or more treats the first file as the baseline and also checks cross-run comparability against every candidate.

### Single-run checks

For every request row, the script checks timestamp monotonicity across `sent`, `exported`, `fetched`, `mapped`, every step of `token_times`, and `done`. For every transfer row, it computes expected NIXL wire bytes from the source model's Hugging Face `AutoConfig` with 256-byte allocation alignment and checks `carried_tokens`, `source_tokens`, and `transfer.nbytes`.

Summary checks verify that saved `requests`, `rejected`, `gpus`, `output_tokens_per_second`, `output_tokens_per_second_per_gpu`, and wall-clock spans agree with the raw rows, and fail whenever any request was rejected or errored.

On steady-state runs (`workload.steady_state = true`), an event sweep over `(sent, +1)` and `(done, -1)` computes time-weighted active concurrency over the core window (from the `c`-th arrival to the `(N - c)`-th completion when `N > 2 * c`). It reports median and p10 concurrency and flags starvation if the median drops below `0.8 * c` or more than 20% of the core window sits below `0.8 * c`.

Output checks report `min/p10/median/max` output token counts per route and flag early termination when `new_tokens >= 16` and either more than 10% of finished requests emit 2 tokens or fewer or the median falls below `0.25 * new_tokens`. Both `bench-serve` and `bench-vllm` keep `"tokens"` on the first 5 finished requests per route via `serialize_rows`. On those rows, `verify/serving.py` flags empty or single-token samples and repetition collapse where consecutive repeated 1 to 4 token n-grams cover more than 50% of the output. Older JSONs without `"tokens"` skip token-quality checks with a note. Passing `--show-samples` decodes and prints the sampled outputs with `AutoTokenizer`.

### Cross-run comparability

When given multiple JSONs, `verify/serving.py` checks each candidate against the baseline for matching GPU type, pinned target `repo@sha`, route GPU count, and workload settings (`steady_state`, `concurrency`, `rate`, `new_tokens`, `data`). When either file is a mixed-route run, it compares aggregate `"mix"` rows rather than one sub-route. Prompt-token median and mean must stay within 2% of baseline, and median output length must stay within 15%.

## Extension checks and GPU tests

Optional extensions place their own checks in `verify/<extension>_checks.py`, subclassing `BenchmarkReplayer` via `benchmarks.main(replayer_type=...)` for non-transformers sources and passing custom `source_export_size` hooks into `serving.check` and `serving.check_file`. Each installed extension documents its verify commands in its own README.

Engine and cluster correctness at `HEAD` is tested in `tests/engine/test_relay.py` (native vs transfer agreement, prefix caching, alignment, and scoring) and `tests/cluster/test_workers.py` (live `Router` over ZeroMQ and NIXL, including a non-identity saved `RidgeMapper` with layer mixing, `key_scale`, and RoPE checked against Hugging Face `DynamicCache` and `verify.benchmarks.map_cache`).

## Commands

```bash
# Local CPU benchmark audit
python verify/benchmarks.py --target results/benchmarks/qwen3-32b/native_h200 \
    --transfer results/benchmarks/qwen3-8b_qwen3-32b/recolor_h200
python verify/benchmarks.py --transfer results/benchmarks/qwen3-8b_qwen3-32b/recolor_h200 \
    --tasks arc_challenge gsm8k_cot --max-fallback-rate 0.0

# GPU Hugging Face replay and corrupted-KV ablation on Modal
make exec PAIR=qwen3-8b-32b CMD="python verify/benchmarks.py \
    --transfer results/benchmarks/qwen3-8b_qwen3-32b/recolor_h200 --replay 5"

# Local CPU serving audit and cross-run comparison
python verify/serving.py results/bench-serve/qwen3-8b_qwen3-32b/run_h200.json --show-samples
python verify/serving.py results/bench-serve-vllm/qwen3-8b_qwen3-32b/baseline_h200.json \
    results/bench-serve/qwen3-8b_qwen3-32b/candidate_h200.json
```
