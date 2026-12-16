# Prepares aligned training/evaluation examples and prefills KV caches one batch at a time
# so GPU memory stays available for large Ridge accumulators.

import gc
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import torch
from resin import Engine
from transformers import PreTrainedTokenizerBase

from experiments.context import Context
from kvrelay.alignment import TokenAlignment
from kvrelay.corpus import PromptText
from kvrelay.engine import PREFILL
from kvrelay.engine.dense.cache import PAGE_TOKENS
from kvrelay.engine.dense.model import DenseModel
from kvrelay.engine.dense.runner import DenseRunner
from kvrelay.kvcache import SequenceKV
from kvrelay.text import pair
from kvrelay.training.residual_fit import FitExample

CUDA = torch.device("cuda")
# Token cap prevents 8k-token prompts from inflating prefill page count by BATCH.
BATCH, BATCH_TOKENS = 16, 16_384
MIN_MAPPED_PREFIX = 32
MAX_HANDOFF_NATIVE = 512
FALLBACK_HANDOFF_MIN_PROMPT = 256
FALLBACK_HANDOFF_TAIL = 128
# Last match inside the trailing window marks where the target starts native prefill.
HANDOFF_PATTERN = re.compile(
    r"(?:\nQuestion:|\nQ:|Answer the question based on the given passages\.|"
    r"What is the correct answer to this question:|<\|im_start\|>user\n)"
)


def handoff_tail_tokens(ids: list[int], tokenizer: PreTrainedTokenizerBase, minimum: int) -> int:
    """Returns trailing native token count for question/tail handoff without mutating prompt ids."""
    max_tail = min(MAX_HANDOFF_NATIVE, len(ids) - MIN_MAPPED_PREFIX)
    if max_tail <= minimum:
        return minimum
    tail_ids = ids[-max_tail:]
    tail_text = tokenizer.decode(tail_ids, skip_special_tokens=False)
    assert isinstance(tail_text, str)
    last_start = -1
    for match in HANDOFF_PATTERN.finditer(tail_text):
        last_start = match.start()
    if last_start >= 0:
        prefix_tokens = len(tokenizer.encode(tail_text[:last_start], add_special_tokens=False))
        tail = len(tail_ids) - prefix_tokens
        return max(minimum, min(tail, max_tail))
    if len(ids) >= FALLBACK_HANDOFF_MIN_PROMPT:
        return max(minimum, min(FALLBACK_HANDOFF_TAIL, len(ids) // 8, max_tail))
    return minimum


type ExampleSplit = tuple[list[FitExample], list[FitExample]]


@dataclass(frozen=True)
class BaseFitData:
    prompts: tuple[list[list[int]], list[list[int]]]
    trained: list[FitExample]
    held: list[FitExample]


def examples(
    context: Context,
    prompts: list[list[int]],
    transfer: bool = False,
    *,
    native: bool = False,
    handoff: Literal["none", "mixed"] = "none",
) -> list[FitExample]:
    source, target = (context.text(model) for model in context.models)
    same = source.tokens_match(target)
    suffix = target.chat_suffix("") if (transfer and native) else []
    result: list[FitExample] = []
    for idx, raw in enumerate(prompts):
        ids = list(raw)
        given_after = list(raw.after) if isinstance(raw, PromptText) and raw.after else []
        given_scored = raw.scored if isinstance(raw, PromptText) else None
        # Transfer keeps the target's trailing chat suffix (with native=True) or last token native.
        kept_back = 1 if transfer else 0
        if suffix and len(ids) > len(suffix) and ids[-len(suffix) :] == suffix:
            kept_back = len(suffix)
        if transfer and handoff == "mixed" and idx % 2 == 1:
            kept_back = handoff_tail_tokens(ids, target.tokenizer, kept_back)
        if same:
            end = len(ids) - kept_back
            aligned = TokenAlignment(tuple(ids), end, 0, tuple(range(end)))
            result.append(
                FitExample(ids, aligned, end, continuation=given_after, scored=given_scored)
            )
            continue
        paired = pair(source, target, ids)
        aligned = paired.transfer(len(paired.target) - kept_back)
        if aligned is None:
            raise ValueError(f"a {len(ids)}-token prompt lines up no source token: {ids[:16]}")
        if transfer:
            length, pairs = aligned.ncaptured_tokens, None
        else:
            length, pairs = len(paired.source), paired.pairs()
        result.append(
            FitExample(
                paired.target,
                aligned,
                length,
                pairs,
                continuation=given_after,
                scored=given_scored,
            )
        )
    return result


# One-batch runner cache leaves GPU memory for ridge accumulators (up to ~60 GB at 8B -> 32B).
class Prefiller:
    def __init__(self, path: Path, longest: int) -> None:
        pages = max(BATCH_TOKENS, longest) // PAGE_TOKENS + BATCH
        self.runner = DenseRunner(path, CUDA, pages=pages, cuda_graphs=False)
        self.engine = Engine(self.runner, context_length=longest + 1)

    @property
    def model(self) -> DenseModel:
        return self.runner.model

    def __call__(self, prompts: Sequence[list[int]]) -> list[SequenceKV]:
        captures = [
            self.runner.capture(
                self.engine.submit(ids, sampling_params=PREFILL).request_id, len(ids)
            )
            for ids in prompts
        ]
        while self.engine.has_work():
            self.engine.step()
        caches: list[SequenceKV] = []
        for capture in captures:
            if capture.kv is None:
                raise RuntimeError("a prefill finished without its capture")
            caches.append(capture.kv)
        return caches

    def __enter__(self) -> Self:
        return self

    # Drop runner references so CUDA memory can be reclaimed before the next model loads.
    def __exit__(self, *_: object) -> None:
        self.engine.close()
        del self.engine, self.runner


class SourcePrefill(Prefiller):
    def __init__(
        self, context: Context, examples: Sequence[FitExample], *, model_path: Path | None = None
    ) -> None:
        longest = max(example.length for example in examples)
        path = context.path(context.pair.source) if model_path is None else model_path
        super().__init__(path, longest)

    def caches(self, batch: Sequence[FitExample]) -> list[SequenceKV]:
        return self([example.source_tokens for example in batch])


def batches(examples: Sequence[FitExample]) -> Iterator[list[FitExample]]:
    batch: list[FitExample] = []
    tokens = 0
    for example in examples:
        size = max(example.length, len(example.target))
        if batch and (len(batch) == BATCH or tokens + size > BATCH_TOKENS):
            yield batch
            batch, tokens = [], 0
        batch.append(example)
        tokens += size
    if batch:
        yield batch


def both_caches(
    sources: SourcePrefill,
    target: Prefiller,
    examples: Sequence[FitExample],
) -> Iterator[tuple[FitExample, SequenceKV, SequenceKV]]:
    for batch in batches(examples):
        own = target([example.target for example in batch])
        yield from zip(batch, sources.caches(batch), own, strict=True)


def free() -> None:
    gc.collect()
    torch.cuda.empty_cache()
