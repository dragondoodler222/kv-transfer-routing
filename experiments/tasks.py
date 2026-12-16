# Benchmark suite definitions, question-handoff boundaries, and per-task identity settings.
# task_settings(limit, {}) feeds capture digests and is pinned by test_benchmark.py.

import json
from collections.abc import Mapping
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

from experiments.config import RESULTS, Model
from kvrelay.evaluation.suite import Benchmark, Metric
from kvrelay.routes import Route

if TYPE_CHECKING:
    from experiments.context import Context

NATIVE = "native"

TASKS = [
    Benchmark("arc_challenge", Metric.ACC_NORM),
    Benchmark("hellaswag", Metric.ACC_NORM),
    Benchmark("winogrande", Metric.ACC),
    Benchmark("mmlu", Metric.ACC, num_fewshot=5),
    # 2048 tokens avoids cutting off Qwen3 CoT; flexible-extract avoids penalizing formatting drift.
    Benchmark(
        "gsm8k_cot",
        Metric.EXACT_MATCH,
        num_fewshot=8,
        filter="flexible-extract",
        max_gen_toks=2048,
    ),
    Benchmark("mmlu_pro", Metric.EXACT_MATCH, num_fewshot=5, limit=50, filter="custom-extract"),
    # Chat turn prevents instruct models from repeating their answer.
    Benchmark("longbench_hotpotqa", Metric.QA_F1, chat=True),
    Benchmark("coqa_local", Metric.F1),
    # Long-context tasks.
    Benchmark("longbench2_cot", Metric.EXACT_MATCH, max_gen_toks=1024, chat=True),
    Benchmark("longbench2_mc", Metric.EXACT_MATCH, max_gen_toks=16, chat=True),
    Benchmark("quality_mc", Metric.EXACT_MATCH, max_gen_toks=16, chat=True),
    Benchmark("gsm_infinite_16k", Metric.EXACT_MATCH, limit=100, max_gen_toks=1024, chat=True),
    Benchmark("gsm_infinite_32k", Metric.EXACT_MATCH, limit=100, max_gen_toks=1024, chat=True),
    Benchmark("babilong_16k", Metric.EXACT_MATCH, max_gen_toks=32, chat=True),
    Benchmark("babilong_32k", Metric.EXACT_MATCH, max_gen_toks=32, chat=True),
]


# Regexes marking where each task's question starts for --question-handoff (last match wins).
QUESTION_STARTS = {
    # Lookbehind matches after the last few-shot answer; plain blank lines appear inside questions.
    "mmlu": r"(?<=\nAnswer: [A-D]\n\n)",
    "gsm8k_cot": "Q:",
    "mmlu_pro": "Question:",
    # Hand off before the instruction so the target doesn't ignore "Only give me the answer".
    "longbench_hotpotqa": "Answer the question based on the given passages.",
    "coqa_local": "Q:",
    "longbench2_cot": "What is the correct answer to this question:",
    "longbench2_mc": "What is the correct answer to this question:",
    "quality_mc": "Question:",
    "gsm_infinite_16k": "Question:",
    "gsm_infinite_32k": "Question:",
    "babilong_16k": "Question:",
    "babilong_32k": "Question:",
}


def hands_off(task: str) -> bool:
    return task in QUESTION_STARTS


def benchmark_tasks(limit: int | None, handoff: bool = False) -> list[Benchmark]:
    tasks: list[Benchmark] = []
    for task in TASKS:
        if limit is not None:
            lowered = limit if task.limit is None else min(limit, task.limit)
            task = replace(task, limit=lowered)
        if handoff and hands_off(task.task):
            task = replace(task, native_from=QUESTION_STARTS[task.task])
        tasks.append(task)
    return tasks


def run_name(name: str, limit: int | None) -> str:
    return name if limit is None else f"{name}_limit{limit}"


# Scoring-only version bumps (kept out of capture digests by gating on records=True).
RECORD_VERSIONS: dict[str, dict[str, str]] = {
    # Official CoQA script scores against all annotator answers including duplicates.
    "coqa_local": {"scoring": "official"},
    # Strip past-tense ("was in") and "at" location prefixes in full-sentence BABILong answers.
    "babilong_16k": {"scoring": "was-at-prefix"},
    "babilong_32k": {"scoring": "was-at-prefix"},
}


def task_settings(
    limit: int | None,
    extra: Mapping[str, str],
    handoff: bool = False,
    records: bool = False,
) -> dict[str, str]:
    # Key order matters: task_settings JSON strings are compared verbatim.
    base = {"lm_eval": version("lm-eval"), **extra}
    if handoff:
        base["handoff"] = "question"
    settings: dict[str, str] = {}
    for task in benchmark_tasks(limit, handoff):
        fields = base | asdict(task)
        # Invalidates pre-change chat records whose question_id included the chat template.
        if task.chat:
            fields["chat_ids"] = "messages"
        if records:
            fields |= RECORD_VERSIONS.get(task.task, {})
        settings[task.task] = json.dumps(fields)
    return settings


# With `trained_native`, the native arms of roles the recipe trains answer on the trained weights,
# named after the recipe and kept apart from the stock models' shared natives.
def arm_directories(
    context: "Context",
    limit: int | None,
    question_handoff: bool = False,
    trained_native: bool = False,
) -> dict[Route, Path]:
    def native(model: Model) -> Path:
        return context.output(RESULTS, "benchmarks", [model], run_name(NATIVE, limit))

    paths = {Route.SOURCE: native(context.pair.source), Route.TARGET: native(context.pair.target)}
    if trained_native:
        for role in context.recipe.trained_roles:
            name = run_name(f"{context.recipe.name}-{role}-{NATIVE}", limit)
            paths[role] = context.output(RESULTS, "benchmarks", context.models, name)
    if context.mapper_name is not None:
        handoff = "-question" if question_handoff else ""
        name = run_name(context.recipe.name + handoff, limit)
        paths[Route.TRANSFER] = context.output(RESULTS, "benchmarks", context.models, name)
    return paths
