# A sentence encoder's embedding of each benchmark question's text, which a router can read before
# any model prefills the prompt. A question's text is its first request from its question start
# (QUESTION_STARTS, last match) on, else the whole request, cut to the encoder's last MAX_TOKENS:
# worked examples and passages are shared or long, and the question is what varies.
#
#   python -m experiments.question_routing.prompt_embeddings --pair qwen3-4b-32b

import argparse
import json
import re
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from einops import rearrange
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.task import ConfigurableTask
from transformers import (
    AutoModel,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from experiments.config import RESULTS, load_pair
from experiments.context import Context
from experiments.tasks import QUESTION_STARTS, benchmark_tasks, task_settings
from kvrelay.evaluation.benchmarks import logged_samples, question_id, task_manager
from kvrelay.evaluation.suite import Benchmark
from kvrelay.files import write_atomically
from kvrelay.text import CHAT, chat_text, is_chat

ENCODER = "BAAI/bge-base-en-v1.5"
REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
NAME = "bge-base-en-v1.5"
# BERT's 512 positions less [CLS] and [SEP].
MAX_TOKENS = 510
BATCH = 64


def embeddings_path(context: Context) -> Path:
    return context.output(RESULTS, "prompt-embeddings", context.models, NAME, ".parquet")


# Logs lm-eval's requests without answering them: scores and generations are left empty.
class SilentLM(LM):
    @property
    def tokenizer_name(self) -> str:
        return "silent"

    def apply_chat_template(
        self, chat_history: list[dict[str, str]], add_generation_prompt: bool = True
    ) -> str:
        return chat_text(chat_history, add_generation_prompt)

    def loglikelihood(
        self, requests: list[Instance], disable_tqdm: bool = False
    ) -> list[tuple[float, bool]]:
        return [(0.0, False)] * len(requests)

    def loglikelihood_rolling(self, requests: Any, disable_tqdm: bool = False) -> list[float]:
        raise NotImplementedError("rolling loglikelihood isn't supported")

    def generate_until(self, requests: list[Instance], disable_tqdm: bool = False) -> list[str]:
        return [""] * len(requests)


# Each question's first request string, keyed by records' question_id.
def question_prompts(benchmark: Benchmark) -> dict[str, str]:
    tasks = cast(dict[str, ConfigurableTask], task_manager().load([benchmark.task])["tasks"])
    prompts: dict[str, str] = {}
    for samples in logged_samples(SilentLM(), benchmark, tasks).values():
        for sample in samples:
            prompts[question_id(sample["arguments"])] = sample["arguments"][0][0]
    return prompts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Embed each benchmark question's prompt text")
    parser.add_argument("--pair", required=True)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args(argv)
    context = Context(load_pair(args.pair), None, args.replace)
    out = embeddings_path(context)
    if out.exists() and not context.replace:
        raise SystemExit(f"{out} exists; --replace rewrites it")
    tokenizer = AutoTokenizer.from_pretrained(ENCODER, revision=REVISION)
    encoder = AutoModel.from_pretrained(ENCODER, revision=REVISION, torch_dtype=torch.float16)
    encoder = encoder.cuda().eval()
    frames: list[pl.DataFrame] = []
    for benchmark in benchmark_tasks(None):
        prompts = question_prompts(benchmark)
        ids = list(prompts)
        tokens = [_tail(tokenizer, _question(benchmark.task, prompts[i])) for i in ids]
        lengths = np.array([len(row) for row in tokens], dtype=np.float64)
        frames.append(
            pl.DataFrame(
                {
                    "task": benchmark.task,
                    "question_id": ids,
                    "tokens": lengths,
                    "embedding": _embed(encoder, tokenizer, tokens),
                }
            )
        )
        print(f"{benchmark.task}: {len(ids)} questions, {lengths.mean():.0f} tokens", flush=True)
    identity = context.identity(context.models) | {
        "encoder": f"{ENCODER}@{REVISION}",
        "text": f"from the question start, last {MAX_TOKENS} tokens, cls pooled and normalized",
        "suite": json.dumps(task_settings(None, {})),
    }
    arrow = pl.concat(frames).to_arrow().replace_schema_metadata(identity)
    write_atomically(out, lambda partial: pq.write_table(arrow, partial))
    print(f"saved {out}", flush=True)


# A request's text: a chat's message contents in order, then anything after the chat.
def _plain(prompt: str) -> str:
    if not is_chat(prompt):
        return prompt
    end = prompt.index(CHAT, 1)
    messages = json.loads(prompt[1:end])["messages"]
    contents = [str(message["content"]) for message in messages]
    return "\n\n".join([*contents, prompt[end + 1 :]]).strip()


def _question(task: str, prompt: str) -> str:
    text = _plain(prompt)
    start = 0
    if task in QUESTION_STARTS:
        for match in re.finditer(QUESTION_STARTS[task], text):
            start = match.start()
    return text[start:]


# Long texts keep their end, where the question is.
def _tail(tokenizer: PreTrainedTokenizerBase, text: str) -> list[int]:
    ids = list(tokenizer.encode(text, add_special_tokens=False))
    cls, sep = cast(int, tokenizer.cls_token_id), cast(int, tokenizer.sep_token_id)
    return [cls, *ids[-MAX_TOKENS:], sep]


# bge's sentence embedding: the [CLS] state, L2-normalized. Batches go shortest first, so little
# of each is padding.
@torch.inference_mode()
def _embed(
    encoder: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, tokens: list[list[int]]
) -> list[list[float]]:
    order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
    out: list[list[float]] = [[] for _ in tokens]
    pad = cast(int, tokenizer.pad_token_id)
    for start in range(0, len(order), BATCH):
        rows = order[start : start + BATCH]
        width = max(len(tokens[i]) for i in rows)
        ids = torch.full((len(rows), width), pad, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for row, i in enumerate(rows):
            ids[row, : len(tokens[i])] = torch.tensor(tokens[i])
            mask[row, : len(tokens[i])] = 1
        hidden = encoder(input_ids=ids.cuda(), attention_mask=mask.cuda()).last_hidden_state
        first = rearrange(hidden[:, :1], "batch 1 hidden -> batch hidden")
        cls = F.normalize(first.float(), dim=-1)
        for row, i in enumerate(rows):
            out[i] = cls[row].tolist()
    return out


if __name__ == "__main__":
    main()
