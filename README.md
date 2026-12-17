# kvrelay

kvrelay transfers KV caches between language models. A *mapper* projects a source model's cached keys and values into a target model's cache space so the target can answer from a prompt the source already prefilled. This repository fits mappers, measures accuracy retention across benchmarks, and serves model pairs across multi-GPU clusters to measure transfer cost and latency savings.

## Layout

- `src/kvrelay/`: core library, independent of specific models, datasets, or cloud infrastructure.
  - `engine/`: Resin-backed dense/MoE runner (`engine/dense/`) with paged KV caches, FlashInfer attention, CUDA graphs, and pipelined KV injection, plus `Relay` (`engine/relay.py`) for prefix-aware batching across source and target engines.
  - `mappers/` and `training/`: Ridge and Recolor linear mappers, key-norm scaling, low-rank KL-trained residuals folded back into linear serving weights, batch packing, and cached teacher hidden states.
  - `cluster/`: multi-GPU serving over ZeroMQ (control plane) and NIXL (RDMA KV plane), with colocated and disaggregated routing.
  - `evaluation/`: lm-eval benchmark harness, schema-v8 per-question parquet records, and paired significance tests.
  - `corpus.py`, `text.py`, `alignment.py`, `kvcache.py`, `models.py`, `files.py`: corpus streaming/splitting, chat rendering, cross-tokenizer token alignment, KV containers, model geometry, and metadata-checked safetensors I/O.
- `experiments/`: CLI (`python -m experiments <pair> <mapper|none> <command>`), corpora (`experiments/data/`), fitting, benchmarking, cluster serving (`experiments/serving/`), vLLM baseline (`experiments/baselines/vllm/`), and figure generation (`experiments/plots/`).
- `configs/`: model revisions (`models.toml`), pairs (`pairs/`), mapper recipes (`mappers/`), and cluster templates (`clusters/`).
- `external/resin/`: vendored Resin scheduler with local patches.
- `verify/`: standalone verification scripts (`benchmarks.py`, `serving.py`) kept independent of the engine, mappers, cluster, evaluation, and experiments via `.importlinter`.
- `modal_app.py`: Modal launcher for single-GPU and multi-GPU runs. `query_cli.py`: interactive client for a served cluster.

See [docs/architecture.md](docs/architecture.md) for the design overview, [docs/verification.md](docs/verification.md) for result verification, and [AGENTS.md](AGENTS.md) for development conventions.

## Setup

```bash
make install           # CPU-only environment and pre-commit / pre-push hooks
uv run modal setup     # once, for GPU work on Modal
```

## Development

```bash
make check             # ruff format/lint, import-linter contracts, pyright
make test              # model-free CPU tests
make ci                # check + test
make test-gpu          # full GPU suite on Modal with uncommitted edits (H100 default, GPU=B200 for B200)
```

## Running experiments

Modal targets run a detached snapshot of `HEAD` so every saved result records an exact commit. Commit before launching. Run `make list` to see available commands, pairs, mappers, and cluster templates.

```bash
make fit PAIR=qwen3-8b-32b MAPPER=recolor-kl-format-mix-2m-short        # fit mapper on the pair's GPU
make benchmark PAIR=qwen3-8b-32b MAPPER=recolor-kl-format-mix-2m-short  # fan out tasks in parallel (TASKS=a,b to limit)
make pull                                                               # fetch Modal results into results/
make report PAIR=qwen3-8b-32b MAPPER=recolor-kl-format-mix-2m-short     # scores, retention, paired p-values
make plots                                                              # render SVG figures from saved results
make plots ARGS="--only paper"                                          # the paper's figures, as PDF and PNG

# Multi-GPU cluster serving and benchmarks
make run PAIR=qwen3-8b-32b MAPPER=recolor-kl-format-mix-2m-short CLUSTER=disaggregated-1-3-h200 ARGS="bench-serve --concurrency 64"
make serve PAIR=qwen3-8b-32b MAPPER=recolor-kl-format-mix-2m-short CLUSTER=disaggregated-1-3-h200
make query                                                              # interactive prompt client

make compare A=ours.parquet B=theirs.parquet                            # question-by-question diff
make exec PAIR=qwen3-8b-32b CMD="..."                                   # unchecked Modal command (GPU=none for CPU)
make cost                                                               # Modal spend this month (DAYS=7 for a week)
```

## Verification

```bash
python verify/benchmarks.py --target <dir> --transfer <dir>             # audit parquet records, provenance, coverage
make exec PAIR=<pair> CMD="python verify/benchmarks.py --transfer <dir> --replay 5"  # HF replay & KV ablation
python verify/serving.py <result.json> [--show-samples]                 # audit serving timelines, bytes, saturation
python verify/serving.py <baseline.json> <candidate.json>               # cross-run serving comparability
```

See [docs/verification.md](docs/verification.md) for the full check list. `kvrelay.evaluation.records.load(path)` loads one task file or an arm directory; `records.task_runs(directory)` returns each task's settings, commit, and timing.
