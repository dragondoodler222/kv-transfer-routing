# Working in this repo

kvrelay moves KV caches between language models. A *mapper* projects a source model's cache into a
target model's cache space so the target can skip prefilling a prompt the source already read. This
repo fits mappers, measures benchmark retention, and serves model pairs on multi-GPU clusters to
measure transfer overhead and latency savings.

## Layout

The core library is in `src/kvrelay/`. It stays free of our specific models, datasets, and cloud
setup; `.importlinter` enforces those boundaries.

- `engine/` runs models on Resin (vendored in `external/resin`). `engine/dense/` implements Qwen3
  and Qwen3-MoE inference: weights, paged KV arena, FlashInfer attention, pipelined KV injection,
  export capture, and CUDA graphs for decode and prefill. Each runner tracks Resin retractions.
  `engine/relay.py` runs native, exporting, and transfer requests across a source and target engine
  (`run()` for benchmarks, `step()` for serving) and warns if retractions climb past 1 in 10
  finished requests.
- `cluster/` serves a pair across one node's GPUs. Each worker runs the `server.py` event loop over
  a backend (`dense.py` for dense/MoE models), reading its JSON settings from an inherited
  `/dev/fd/<n>` descriptor. The router picks workers and records per-request timelines. Caches move
  over NIXL and control messages over ZeroMQ.
- `mappers/` has Ridge and Recolor (`ridge.py`, `ridge_fit.py`), target key-norm scaling
  (`key_norm.py`), and the KL-trained low-rank residual (`residual.py`) that folds back into plain
  linear serving weights. `training/` has batch packing and length buckets (`batches.py`), cached
  teacher hidden states (`teacher_cache.py`), KL losses (`losses.py`), HF forward/backward helpers
  (`hf_models.py`), the optimizer loop (`trainer.py`), and KL residual fitting (`residual_fit.py`).
- `corpus.py` defines the `Corpus` protocol, mixtures, filters, and held-out splits. `text.py`
  handles prompt rendering and chat suffixes; `alignment.py` aligns tokens across different
  tokenizers using HeteroFold's rule.
- `evaluation/` runs lm-eval benchmarks across routes and writes per-question parquet files
  (`records.py`, schema version 8: exact `generated_tokens`, `native_fallback` flags, and per-task
  retraction counts).

Experiment-specific code lives in `experiments/`:

- `config.py`, `recipes.py`, `context.py`, `registry.py`, `provenance.py`: TOML schemas, canonical
  output paths, identity checks, and CLI dispatch.
- `data/`: Hugging Face dataset wrappers and pinned corpora (`corpora.py`, `d3.py`, `synthetic.py`).
- `fit.py`, `fit_examples.py`, `fit_residual.py`, `captures.py`, `engines.py`: mapper fitting,
  prompt capture files, and single-GPU runner budgeting (`engine/dense/memory.py`).
- `benchmark.py`, `tasks.py`, `report.py`, `compare_records.py`, `plots/`: benchmarking, local
  reporting, parquet diffs, and SVG figure generation.
- `serving/` and `baselines/vllm/`: cluster launch (`cluster.py`), HTTP serving (`serve.py`),
  steady-state `bench-serve` (`bench.py`), and the unmodified vLLM baseline.
- `extensions.py` and `external.py`: discovery hooks for optional extensions. Any installed
  extension documents its own files and commands in its own README.

Top-level configs, launchers, and audits:

- `configs/`: `models.toml` pins each model's revision; `pairs/` pair two models with runner
  settings and a GPU type; `mappers/` define fitting recipes; `clusters/` define GPU pools and
  routes. Configs support `base = "<name>"` inheritance and typed name templates like
  `target-only-{ngpus:int}-{gpu:gpu}` (e.g. `CLUSTER=target-only-4-h200`).
- `modal_app.py`: launches single-GPU and cluster jobs on Modal. `query_cli.py`: interactive HTTP
  client for a served cluster.
- `verify/`: standalone audits (`benchmarks.py`, `serving.py`) kept independent of `engine/`,
  `mappers/`, `cluster/`, `evaluation/`, `training/`, and `experiments/` via `.importlinter`
  (reusing only `text`, `alignment`, `models`, and `routes`). See `docs/verification.md`.

## Commands

- `make check`: `ruff format --check`, `ruff check`, `lint-imports`, and `pyright`.
- `make test`: model-free CPU tests. `make ci`: `check` + `test`.
- `make test-gpu`: full GPU suite on Modal (H100 default, `GPU=B200` for B200), including
  uncommitted edits. Batch changes before running it.
- `make cost`: this month's Modal spend by day (`DAYS=7` for the last week).
- `make list`: lists commands, pairs, mappers, and cluster templates.

CLI commands take the form `python -m experiments <pair> <mapper|none> <command> [options]`.
Locally, `... check <command>` validates a launch without running it, and
`make compare A=... B=...` diffs two record files question by question. Modal targets:

- `make fit PAIR=... MAPPER=...` (`ARGS="--replace"` to overwrite mismatched outputs).
- `make benchmark PAIR=... MAPPER=...` (one container per task; `TASKS=a,b` to limit;
  `ARGS="--limit 50"` for flags).
- `make run PAIR=... MAPPER=... [CLUSTER=...] ARGS="..."` (single-GPU or cluster `bench-serve`).
- `make serve PAIR=... MAPPER=... CLUSTER=...` (HTTP server for `make query`; `DRAIN=1` drains
  in-flight requests on stop).
- `make exec PAIR=... CMD="..."` (unchecked command; `GPU=none` for CPU).
- `make pull` fetches Modal results; `make report PAIR=... MAPPER=...` prints scores, retention,
  and paired p-values locally.

Every Modal launch except `make test-gpu` runs a snapshot of `HEAD`. Commit before launching so
results record the right commit. Detached targets (`fit`, `benchmark`, `run`, `exec`) survive
laptop disconnects; wrap long runs with `setsid nohup ... &` so logs survive too.

## Experiment conventions

All outputs go through `Context.output` as `<results|artifacts>/<kind>/<models>/<name>_<gpu>`.
Model revisions, GPU type, and recipe settings are stored in file metadata as an identity and
checked before reuse or overwrite. Mismatched files are refused unless `--replace` is passed, which
prints the differing keys before overwriting.

Native results are keyed by model alone and shared across pairs. Compare arms only on the same GPU
type: bf16 outputs vary across architectures and batch shapes, and on Qwen3-30B-A3B near-tied MoE
routing can move a choice score by ~1 nat. Judge arms with paired tests over many questions, never
single examples. Fit a mapper before transferring with it; `benchmark` runs only missing
`(arm, task)` pairs at schema version 8. Do not launch two benchmark runs that write the same arm
and task. When splitting questions into train and test, split by subtask so shared few-shot
prefixes stay together.

## Code style

- Annotate tensor shapes on public functions with `jaxtyping`, and reshape with `einops` using
  named dimensions instead of manual `view`/`permute` arithmetic.
- Use library functions when available; if keeping a custom implementation, comment why.
- Keep comments clear and purposeful: explain non-obvious design decisions, buffer or stream
  invariants, math, and hardware quirks in plain English. Skip line-by-line narration and historical
  changelogs (use git history). Prefer plain loops and named intermediates over dense
  comprehensions.
- Use descriptive names; avoid vague single-word nouns and `_Underscored` top-level classes.
- Commit messages are a single lowercase line with no body or trailers. Patches inside
  `external/resin` stay small with capitalized commit messages; never rewrite its vendoring commit.
- Tests check the engine against Hugging Face fp32 within HF's bf16 error, or token-for-token on
  clear greedy prompts. Shared helpers live in `tests/helpers.py`, GPU fixtures in
  `tests/conftest.py`.
- The dev laptop has 15 GB RAM: run only lint, type checks, `make strip`, and model-free CPU tests
  locally, one at a time. Run anything that loads models, tokenizers, datasets, or large files on
  Modal (`make exec GPU=none` when no GPU is needed).
