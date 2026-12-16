# Architecture

kvrelay maps a source model's KV cache into a target model's cache space so the target can decode
from a prompt the source has already prefilled.

## Package layout

The codebase is split into three top-level areas with import boundaries enforced by `.importlinter`:

- `experiments/`: CLI commands, TOML configs, corpora, mapper fitting, benchmarking, cluster
  launchers, and plotting.
- `src/kvrelay/`: the core library, kept free of our specific models, datasets, and cloud setup.
  Dependencies inside `src/kvrelay/` only flow downward through five layers:
  1. `cluster/` and `evaluation/`
  2. `engine/` and `training/`
  3. `mappers/`
  4. `models.py` and `text.py`
  5. `alignment.py`, `corpus.py`, `files.py`, `kvcache.py`, and `routes.py`
- `verify/`: independent result audits that stay isolated from `engine/`, `mappers/`, `cluster/`,
  `evaluation/`, `training/`, and `experiments/` (reusing only `text`, `alignment`, `models`, and
  `routes`). Keeping the audit code separate ensures bugs in the serving or benchmarking path cannot
  mask themselves during verification. See [docs/verification.md](verification.md).

Nothing in `src/kvrelay/` imports `experiments/`, Hugging Face `datasets`, or `lm_eval` (apart from
`evaluation/benchmarks.py`).

## How a KV cache gets mapped

Before any projection weights run, `alignment.py` and `text.py` line up positions between the two
tokenizers. When source and target share a vocabulary, tokens align 1:1. When they use different
tokenizers, `transfer_alignment` follows HeteroFold's rule: each target prompt token maps to the
latest source token whose character span ends at or before it.

Both cases keep the trailing boundary native: the target computes its own trailing chat suffix
(`native_tokens`, or the final token on non-chat prompts) natively so the first generated token
attends over real target states at the turn boundary. Opening chat prefixes are handled differently
between the two cases. Same-tokenizer pairs currently map straight through the opening chat template
(`head = 0` via `TokenAlignment.identity`), while cross-tokenizer pairs feed the source plain text
with BOS only and let the target compute its own opening chat prefix (`[0, head)`) natively. That
avoids projecting mismatched chat-template special tokens across vocabularies, at the cost of a
small amount of native prefix recomputation and a slight asymmetry with same-tokenizer pairs (tracked
in `TODO.md`).

Linear mapping lives in `mappers/` (`ridge.py`, `ridge_fit.py`, `key_norm.py`). For each target
layer, `ridge_fit.py` picks the top-k source layers by R^2 and solves a regularized linear map from
unrotated source K/V states to unrotated target K/V states, with an optional Recolor whitening step
to match target covariance. When `key_norm` is enabled, mapped keys are rescaled to match the
target's `k_norm` RMSNorm scale before target RoPE is applied, using a fused Triton kernel
(`scale_keys_inplace_cuda`) on GPU and `apply_inv_key_scale` in PyTorch on CPU.

Plain Ridge or Recolor mappers leave substantial accuracy on the table on harder tasks, so our
end-to-end KL residual update has been crucial for recovering benchmark performance in practice.
`mappers/residual.py` wraps a frozen `RidgeMapper` with a trainable low-rank update (plus an
optional bias) and optimizes it against teacher continuation logprobs. The training stack lives in
`training/`: batch packing and length buckets (`batches.py`), KL loss (`losses.py`), AdamW with
fp32 master weights (`trainer.py`), Hugging Face forward/backward helpers for both target and source
models (`hf_models.py`), a single-file mmapped teacher hidden-state cache (`teacher_cache.py`), and
the residual fitting loop (`residual_fit.py`, driven by `experiments/fit_residual.py`). Once
training finishes, `fold_into_ridge()` merges the low-rank factors back into `RidgeMapper`'s plain
linear weights, so serving pays no extra compute or memory overhead over linear Ridge.

## Single-GPU engine and relay

`DenseRunner` (`engine/dense/`) runs inference on top of Resin's scheduler. It currently targets
Qwen3 and Qwen3-MoE, though the structure extends cleanly to other dense transformer families like
Llama (we previously supported Llama and removed the Llama-specific code to keep the runner lean).
The package owns the paged KV arena (`cache.py`), FlashInfer attention (`attention.py`: FA3/FA2 on
Hopper, TRT-LLM-gen long prefill and CuTe DSL decode on Blackwell), piecewise prefill and decode
CUDA graphs (`runner.py`), and single-GPU memory budgeting (`memory.py`).

When a source request runs in export mode, the runner copies rotated source keys and values
(starting from position 0) out of paged cache slots into contiguous buffers. Keeping capture in
rotated space lets source prefill run untouched; `RidgeMapper` strips source RoPE with negated
positions right before multiplying by the linear weights. On the target side, materializing all
mapped layers at once would waste transient VRAM and stall layer 0 until the last layer finishes.
Instead, pipelined injection maps one layer at a time on a secondary CUDA stream while earlier
layers execute on the compute stream, writing mapped K/V directly into the target's paged KV arena
and overlapping projection with attention before computing the remaining native suffix.

`Relay` (`engine/relay.py`) coordinates a source and target engine on one GPU. It maintains
prefix-aware request lanes so prompts sharing a prefix batch well, isolates native, mapper, and
alignment pages under separate namespaces in Resin's prefix cache so transferred and native caches
never collide, caps in-flight capture memory (`CAPTURE_TOKENS`) so stalled transfers cannot exhaust
VRAM, and monitors Resin retractions. Offline benchmarks drive it to completion with `run()`; online
serving loops advance it one step at a time with `step()`.

## Multi-GPU cluster serving

```
HTTP Frontend (frontend.py)
      |
      v
Router (router.py)  ---- ZeroMQ control plane ---->  Source Worker(s) (server.py + dense.py)
                                                            |
                                                      NIXL RDMA KV
                                                            v
                    ---- ZeroMQ control plane ---->  Target Worker(s) (server.py + dense.py)
```

Each worker process runs the event loop in `cluster/server.py` around a backend (`cluster/dense.py`),
reading its JSON settings from an inherited `/dev/fd/<n>` file descriptor. Because NIXL memory
registration is too slow to repeat per transfer, each worker pre-registers one large GPU buffer
managed by a first-fit allocator (`NIXLBufferAllocator` in `cluster/pool.py`).

On a disaggregated transfer route, the router sends prefill to a source worker, which stages its
captured KV into its registered pool and replies with the tensor layout. The router forwards that
handle to a target worker, which reads the remote bytes directly over NIXL RDMA, frees the source's
staging slot via completion notification, maps the KV into its paged arena, and streams output
tokens back to the router. On a colocated route, one worker hosts both models on the same GPU and
maps in-process without NIXL.

`experiments/serving/bench.py` drives steady-state concurrency or Poisson arrival workloads against
a running cluster and records per-request stage timestamps (`exported`, `fetched`, `mapped`,
`token_times`, `done`), sampled output tokens, worker metrics, and wire bytes.

## Evaluation and reproducibility

Every model revision is pinned in `configs/models.toml`, and every saved artifact or result goes
through `Context.output` with its identity metadata checked before reuse or overwrite.
`evaluation/records.py` writes schema-v8 parquet files per `(arm, task)` storing exact
`generated_tokens`, choice logprobs, `transferred_tokens`, `native_fallback` flags, and retraction
counts. `experiments/report.py` computes scores, retention, and paired McNemar or permutation
p-values, while `verify/benchmarks.py` and `verify/serving.py` independently audit saved records,
HF replay (with corrupted-KV ablation), serving timelines, wire bytes, saturation, and cross-run
comparability.
