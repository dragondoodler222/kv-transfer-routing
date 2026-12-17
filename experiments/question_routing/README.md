# Question routing frontiers

Score-against-cost frontiers of routers that send each benchmark question to one of a pair's
options: `stay` (the source answers), `transfer` (the target answers from the mapped cache),
`handoff` (a question-handoff transfer) or `recompute` (the target prefills the prompt itself).
Routers predict each option's utility and pick the best less a cost penalty; sweeping the penalty
traces a frontier. The header comments of `frontiers.py` and `full.py` define the routers, cost
model and decision rules.

- `routers.py`: model-free math (cross-fitted ridge and k-nearest-neighbour predictors, the
  one-stage and two-stage penalty sweeps, frontier envelopes).
- `prompt_embeddings.py`: bge-base-en-v1.5 embeddings of each question's text, which routers read
  before any prefill.
- `frontiers.py`: one pair's frontiers.
- `full.py`: two-stage routing across both directions of a pair of models (`full-handoff`, and
  `full-semi-handoff` without recompute).

## Inputs

Each pair needs, from `make benchmark` on the full suite (no `--limit`):

- the transfer arm with `--router-features` (the source's key and value summaries of every
  transferred prompt, which the late routers read);
- the question-handoff transfer arm (`ARGS="--question-handoff"`);
- the native arms and, under this extension's default `--trained-native`, the native arms of the
  roles the recipe trains with a native share (`ARGS="--trained-native"`).

Costs read bench-serve results of the `source` and `target` routes, one route per run, on `--cluster` (default `disaggregated-1-3-<gpu>`) at two
workloads, 4096 prompt tokens with 128 new and 1024 with 512:

    make run PAIR=qwen3-4b-32b MAPPER=none CLUSTER=disaggregated-1-3-b200 ARGS="bench-serve \
        --routes source --prompt-tokens 4096 --new-tokens 128 --concurrency 128 --requests 384 \
        --suffix-tokens 64"

A transfer prefills at the source route's rate and decodes at the target's: a transfer run
charges both pools for the whole run while one idles, which isn't linear in tokens. A missing
result names the exact run it needs. Bench-serve serves stock models, so a trained model's
measured cost is its stock model's.

## Commands

Embed the questions once per pair, on a GPU:

    make exec PAIR=qwen3-4b-32b CMD="python -m experiments.question_routing.prompt_embeddings \
        --pair qwen3-4b-32b"
    make exec PAIR=qwen3-32b-4b CMD="python -m experiments.question_routing.prompt_embeddings \
        --pair qwen3-32b-4b"

One pair's frontiers:

    make exec PAIR=qwen3-4b-32b CMD="python -m experiments.question_routing.frontiers \
        --pair qwen3-4b-32b --mapper recolor-kl-d3-src-full-qh"
    make exec PAIR=qwen3-32b-4b CMD="python -m experiments.question_routing.frontiers \
        --pair qwen3-32b-4b --mapper recolor-kl-d3-tgt-attn-qh-native"

Two-stage routing across both directions, with those pairs and mappers as defaults:

    make exec PAIR=qwen3-4b-32b CMD="python -m experiments.question_routing.full"

Both take `--cluster`, `--no-trained-native` and `--replace`. They run
on CPU (`GPU=none`) and use a GPU for the ridge and neighbour fits when there is one.

## Figures

`make pull` also fetches `question-routing/`. `make plots ARGS="--only paper"` then draws the
paper's figures into `results/plots/`: the serving system (`paper_system`), each routing system's
frontier beside its routing shares (`paper_routing_up`, `paper_routing_down`, `paper_routing_six`,
`paper_routing_final_mix`) and every frontier on one plot (`paper_routing_frontiers`), from both
per-pair results and the two-stage one (`plots.py`). The 14B mark needs a two-stage result priced
with `--alone-pairs`, as `full.py` does by default.

## Outputs

`results/prompt-embeddings/<models>/bge-base-en-v1.5_<gpu>.parquet`: per question its task, id,
encoder tokens and embedding.

`results/question-routing/<models>/<mapper>_<gpu>.json` (per pair) and
`results/question-routing/<up models>/full-<up mapper>+<down mapper>_<gpu>.json` (two-stage), with
`-stock-native` before the GPU when a per-pair run reads only stock natives (under
`--no-trained-native` or for a recipe without a native share) and when a two-stage run is under
`--no-trained-native`:

- `mechanisms`: each mechanism's options, in the order of option shares. Per pair `handoff`;
  two-stage `full-handoff` and `full-semi-handoff`, as `<up|down>:<option>`.
- `questions`: questions per task.
- `budgets` and `at_budgets`: each frontier's best macro score within each cost share.
- `curves`: `<mechanism>/<router>` frontiers as `[cost share, macro score, option
  shares]`, and `.../fixed` as `[cost share, macro score]` of always taking each option.
  Two-stage routers are named `<early>+<late>`.
- `alone`: each model answering every question alone, its macro score and measured cost share.
  Two-stage results also price each `--alone-pairs` pair's source (by default Qwen3-14B) as
  `<pair>:source`.
- `cost_unit` (two-stage): costs are shares of the up pair's target (the 32B) answering every
  question alone. Per pair, they are shares of always recomputing.
