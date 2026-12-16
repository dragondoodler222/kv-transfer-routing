# Prompts files that an external source captures ahead of time, built on CPU from a corpus.
# A file holds each prompt's source tokens (`<key>.source`), often the target's (`<key>.target`),
# and for a grouped corpus one index list per group (`task.<group>`). Captures take many GPU
# hours. Their names, keys, dtypes and identities stay frozen, and a prompts file is never replaced.

import hashlib
import json
import re
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors.torch import save_file
from torch import Tensor

from experiments.config import ARTIFACTS
from experiments.context import Context
from experiments.data.corpora import corpus, data_identity
from experiments.tasks import benchmark_tasks, run_name, task_settings
from kvrelay.corpus import Corpus, packed
from kvrelay.files import write_atomically
from kvrelay.routes import Route
from kvrelay.text import pair

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvrelay.evaluation.suite import Benchmark

type Prompts = tuple[dict[str, Tensor], dict[str, str]]
# One corpus prompt's tensors, keyed by the name after `<key>.`, or None to skip the prompt.
type Entry = Callable[[list[int]], dict[str, Tensor] | None]


# Numbers prompts smallest group first so small groups can be read while larger ones capture.
# Groups share the keys of prompts they have in common.
def grouped_prompts(groups: Mapping[str, Collection[tuple[int, ...]]]) -> Prompts:
    index: dict[tuple[int, ...], int] = {}
    for prompts in sorted(groups.values(), key=lambda p: sum(map(len, p))):
        for ids in sorted(prompts):
            if ids not in index:
                index[ids] = len(index)
    tensors: dict[str, Tensor] = {}
    tokens = 0
    for ids, i in index.items():
        tensors[f"bench.{i}.source"] = torch.tensor(ids, dtype=torch.int32)
        tokens += len(ids)
    for group, prompts in groups.items():
        numbers = sorted(index[ids] for ids in prompts)
        tensors[f"task.{group}"] = torch.tensor(numbers, dtype=torch.int64)
    return tensors, {"prompts": str(len(index)), "tokens": str(tokens)}


# Each suite's prompts share one file, and a capture reads the tasks of one suite. Suites are
# frozen with their captures, so a new benchmark task needs a new suite.
BENCHMARK_SUITES = {
    "benchmarks": (
        "arc_challenge",
        "hellaswag",
        "winogrande",
        "mmlu",
        "gsm8k_cot",
        "mmlu_pro",
        "longbench_hotpotqa",
        "coqa_local",
    ),
    "benchmarks-long": (
        "longbench2_cot",
        "longbench2_mc",
        "quality_mc",
        "gsm_infinite_16k",
        "gsm_infinite_32k",
        "babilong_16k",
        "babilong_32k",
    ),
}


# Prompts files record no device. Tokenization doesn't depend on it, and they're built on CPU.
@dataclass(frozen=True)
class Capture:
    name: str
    identity: dict[str, str]


def capture_path(context: Context, name: str) -> Path:
    return context.output(ARTIFACTS, "captures", context.models, name, ".safetensors")


def write_prompts(path: Path, identity: Mapping[str, str], prompts: Prompts) -> None:
    tensors, metadata = prompts
    write_atomically(path, lambda partial: save_file(tensors, partial, dict(identity) | metadata))


def packed_capture(context: Context, data: str, prompt_tokens: int) -> Capture:
    identity = (
        context.identity(context.models, device=False)
        | data_identity(corpus(data))
        | {"prompt_tokens": str(prompt_tokens)}
    )
    return Capture(f"serve-{data}-tokens{prompt_tokens}", identity)


# The corpus's prompts packed into `prompt_tokens` target tokens each, read by the source as text.
def packed_prompts(context: Context, data: str, prompt_tokens: int, count: int) -> Prompts:
    source, target = (context.text(model) for model in context.models)
    stream = packed(corpus(data).prompts(target.tokenizer), prompt_tokens)
    tensors: dict[str, Tensor] = {}
    for i in range(count):
        ids = next(stream, None)
        if ids is None:
            raise SystemExit(f"{data} ran out after {i} prompts of {prompt_tokens} tokens")
        both = pair(source, target, ids)
        tensors[f"serve.{i}.source"] = torch.tensor(both.source, dtype=torch.int32)
        tensors[f"serve.{i}.target"] = torch.tensor(both.target, dtype=torch.int32)
    return tensors, {"prompts": str(count)}


def benchmark_suite(tasks: Collection[str]) -> str:
    if not tasks:
        raise ValueError("benchmark_suite requires at least one task")
    for name, members in BENCHMARK_SUITES.items():
        if set(tasks) <= set(members):
            return name
    raise SystemExit(
        "standard and long-context benchmark tasks use separate captures; run them separately"
    )


def _suite_tasks(name: str, limit: int | None) -> list["Benchmark"]:
    return [task for task in benchmark_tasks(limit) if task.task in BENCHMARK_SUITES[name]]


# Per-task digests let us add or drop a task without invalidating other tasks' captures.
def _task_digests(name: str, limit: int | None) -> dict[str, str]:
    settings = task_settings(limit, {})
    digests: dict[str, str] = {}
    for task in _suite_tasks(name, limit):
        digests[f"task.{task.task}"] = hashlib.sha256(settings[task.task].encode()).hexdigest()[:16]
    return digests


# Readers name the tasks they read, and check only those tasks' digests.
def benchmark_capture(context: Context, limit: int | None, tasks: Collection[str]) -> Capture:
    name = benchmark_suite(tasks)
    digests = _task_digests(name, limit)
    identity = context.identity(context.models, device=False)
    for task in tasks:
        identity[f"task.{task}"] = digests[f"task.{task}"]
    return Capture(run_name(name, limit), identity)


# A benchmark suite as a grouped corpus. A task's prompts are the source tokens its transfers carry.
# Finding them takes both models' tokenizers, which `Corpus.prompts` doesn't get.
def benchmark_prompts(context: Context, name: str, limit: int | None) -> Prompts:
    from kvrelay.evaluation.benchmarks import run_benchmark

    source, target = (context.text(model) for model in context.models)
    groups: dict[str, set[tuple[int, ...]]] = {}
    for task in _suite_tasks(name, limit):
        # Passing relay=None dry-runs with tokenizers only to collect source prompts.
        collected = groups[task.task] = set()
        run_benchmark(None, source, target, "export", task, [Route.TRANSFER], collected=collected)
        print(f"{task.task}: {len(collected)} source prompts", flush=True)
    tensors, metadata = grouped_prompts(groups)
    return tensors, _task_digests(name, limit) | metadata


# Training prompts until their target tokens reach `tokens`, then `held` held-out prompts, keyed
# `train.<i>` and `held.<i>` in the order the corpus streams them.
def split_prompts(
    data: Corpus, tokenizer: "PreTrainedTokenizerBase", tokens: int, held: int, entry: Entry
) -> Prompts:
    training, held_out = data.streams(tokenizer)
    tensors: dict[str, Tensor] = {}
    keys: list[str] = []

    def add(key: str, entries: dict[str, Tensor]) -> None:
        keys.append(key)
        for name, tensor in entries.items():
            tensors[f"{key}.{name}"] = tensor

    total = 0
    trained = 0
    while total < tokens:
        entries = _next_entry(training, entry)
        if entries is None:
            raise SystemExit(f"{data.name} ran out before {tokens} training tokens")
        add(f"train.{trained}", entries)
        trained += 1
        total += len(entries["target"])
    kept = 0
    while kept < held:
        entries = _next_entry(held_out, entry)
        if entries is None:
            raise SystemExit(f"{data.name} ran out before {held} held-out prompts")
        add(f"held.{kept}", entries)
        kept += 1
    metadata = {
        "keys": json.dumps(keys),
        "tokens": str(total),
        "train_prompts": str(trained),
        "held_prompts": str(kept),
    }
    return tensors, metadata


def _next_entry(stream: Iterator[list[int]], entry: Entry) -> dict[str, Tensor] | None:
    for ids in stream:
        entries = entry(ids)
        if entries is not None:
            return entries
    return None


# A capture and the function that builds its prompts. Building is deferred so that an existing
# file's identity is checked first.
type CapturePlan = tuple[Capture, Callable[[], Prompts]]


# A kind of prompts file. Its pattern matches the capture names it writes, with a named group for
# each field it reads. `make` turns the fields into the capture. A counted layout draws as many
# prompts as asked. A grouped layout's capture checks the settings of the groups asked for, or of
# every group.
@dataclass(frozen=True)
class CaptureLayout:
    pattern: str
    make: Callable[[Context, dict[str, str], int | None, list[str]], CapturePlan]
    counted: bool = False
    grouped: bool = False


def _packed(
    context: Context, fields: dict[str, str], count: int | None, tasks: list[str]
) -> CapturePlan:
    data, prompt_tokens = fields["corpus"], int(fields["tokens"])
    assert count is not None
    return packed_capture(context, data, prompt_tokens), lambda: packed_prompts(
        context, data, prompt_tokens, count
    )


def _benchmarks(
    context: Context, fields: dict[str, str], count: int | None, tasks: list[str]
) -> CapturePlan:
    name = fields["suite"]
    limit = int(fields["limit"]) if "limit" in fields else None
    members = list(BENCHMARK_SUITES[name])
    unknown = [task for task in tasks if task not in members]
    if unknown:
        raise SystemExit(f"{name} has no tasks {unknown}. Its tasks: {', '.join(members)}")
    capture = benchmark_capture(context, limit, tasks or members)
    return capture, lambda: benchmark_prompts(context, name, limit)


PACKED = CaptureLayout(r"serve-(?P<corpus>.+)-tokens(?P<tokens>[1-9]\d*)", _packed, counted=True)
BENCHMARKS = CaptureLayout(
    rf"(?P<suite>{'|'.join(map(re.escape, BENCHMARK_SUITES))})(?:_limit(?P<limit>[1-9]\d*))?",
    _benchmarks,
    grouped=True,
)
LAYOUTS = (PACKED, BENCHMARKS)


def find_capture(
    context: Context,
    name: str,
    count: int | None = None,
    tasks: Collection[str] = (),
    layouts: Collection[CaptureLayout] = LAYOUTS,
) -> tuple[CaptureLayout, Capture, Callable[[], Prompts]]:
    matched: list[tuple[CaptureLayout, dict[str, str]]] = []
    for layout in layouts:
        found = re.fullmatch(layout.pattern, name)
        if found is not None:
            # Optional groups the name leaves out are absent.
            fields = {key: value for key, value in found.groupdict().items() if value is not None}
            matched.append((layout, fields))
    if len(matched) != 1:
        patterns = ", ".join(layout.pattern for layout in layouts)
        raise SystemExit(f"{name!r} names no single kind of capture. Capture names: {patterns}")
    layout, fields = matched[0]
    if layout.counted and count is None:
        raise SystemExit(f"{name} draws a chosen number of prompts: give a count")
    if not layout.counted and count is not None:
        raise SystemExit(f"{name} takes no count. Its name says which prompts it holds.")
    if tasks and not layout.grouped:
        raise SystemExit(f"{name} groups its prompts by no task")
    try:
        capture, build = layout.make(context, fields, count, list(tasks))
    except ValueError as error:
        raise SystemExit(f"{name}: {error}") from None
    return layout, capture, build
