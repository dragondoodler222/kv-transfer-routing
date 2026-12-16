import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from experiments.__main__ import check
from experiments.tasks import QUESTION_STARTS, TASKS
from helpers import IDENTITY, downgrade_parquet, record, task_run
from kvrelay.evaluation import records
from kvrelay.evaluation.benchmarks import task_manager
from kvrelay.evaluation.records import ResultDir, RouteInfo, TaskRun, task_runs
from kvrelay.evaluation.significance import mcnemar_pvalue, paired_pvalue, sign_flip_pvalue
from kvrelay.evaluation.tasks.babilong_local import utils as babilong
from kvrelay.evaluation.tasks.coqa_local import utils as coqa
from kvrelay.evaluation.tasks.gsm_infinite import utils as gsm_inf
from kvrelay.evaluation.tasks.longbench2_cot import utils as lb2
from kvrelay.evaluation.tasks.quality_mc import utils as quality

ROUTE = RouteInfo("native", "a", "a")


def test_coqa_leave_one_out_scoring() -> None:
    doc = {
        "story": "Ann has a red ball.",
        "questions": {"input_text": ["Who has a ball?", "What color is it?"]},
        "answers": {"input_text": ["Ann", "red"]},
        "additional_answers": {
            "0": {"input_text": ["Ann", "Red"]},
            "1": {"input_text": ["Ann", "red"]},
            "2": {"input_text": ["Ann", "dark red"]},
        },
    }
    assert coqa.doc_to_target(doc) == ["red", "Red", "red", "dark red"]
    # Leave-one-out over all 4 annotator golds (not deduplicated): "dark red" scores (3 + 2/3)/4.
    assert coqa.process_results(doc, ["red\nQ: more"]) == {"em": 1.0, "f1": 1.0}
    scores = coqa.process_results(doc, [" dark red"])
    assert scores["em"] == 3 / 4
    assert abs(scores["f1"] - (3 + 2 / 3) / 4) < 1e-12


def test_significance_tests() -> None:
    assert mcnemar_pvalue(0, 0) == 1.0
    assert mcnemar_pvalue(3, 3) == 1.0
    assert mcnemar_pvalue(5, 0) == pytest.approx(0.0625)
    assert mcnemar_pvalue(0, 5) == mcnemar_pvalue(5, 0)
    assert sign_flip_pvalue(np.zeros(50), 1000) == 1.0
    shifted = np.random.default_rng(1).normal(0.5, 0.1, 50)
    assert sign_flip_pvalue(shifted, 1000) == pytest.approx(2 / 1001)
    a, b = np.array([1.0, 1, 1, 1, 1, 0]), np.array([0.0, 0, 0, 0, 0, 0])
    assert paired_pvalue(a, b) == mcnemar_pvalue(5, 0)
    assert paired_pvalue(a * 0.9, b) == sign_flip_pvalue(a * 0.9 - b, 10_000)


def test_records_save_identity_schema_and_flags(tmp_path: Path) -> None:
    arm = ResultDir(tmp_path / "arm", IDENTITY, ROUTE)
    assert arm.tasks() == {}
    arm.save("a", task_run(), [record("a", 0), record("a", 1)])
    arm.save("b", task_run(commit="d"), [record("b", 0)])
    arm.save("a", task_run(settings="t"), [record("a", 0, 0.0)])
    assert (
        arm.tasks()
        == task_runs(arm.directory)
        == {"a": task_run(settings="t"), "b": task_run(commit="d")}
    )
    assert arm.records("a")["score"].to_list() == [0.0]
    assert arm.records("b")["question_id"].to_list() == ["b-0"]
    loaded = records.load(arm.directory)
    assert loaded["benchmark"].to_list() == ["a", "b"]
    assert set(loaded["method"]) == {"native"}
    assert loaded["source_token_hashes"].to_list() == [[None, None]] * 2
    assert not list(arm.directory.glob("*.partial-*"))

    other = ResultDir(tmp_path / "arm", IDENTITY | {"gpu": "H100"}, ROUTE)
    with pytest.raises(ValueError, match="gpu: 'B200', want 'H100'"):
        other.tasks()
    with pytest.raises(ValueError, match="gpu: 'B200', want 'H100'"):
        other.records("a")

    arm_schema = ResultDir(tmp_path / "schema", IDENTITY, ROUTE)
    arm_schema.save("a", task_run(), [record("a", 0)])
    path = arm_schema.directory / "a.parquet"
    for version, drop in ((b"0", ()), (b"6", ("native_fallback",))):
        downgrade_parquet(path, version, drop)
        with pytest.raises(ValueError, match="schema version"):
            records.load(path)
        assert task_runs(arm_schema.directory) == {}
        assert arm_schema.tasks() == {}
        replacing = ResultDir(tmp_path / "schema", IDENTITY, ROUTE, redo=lambda *_: True)
        assert replacing.tasks() == {}
        replacing.save("a", task_run(), [record("a", 0)])
        assert set(arm_schema.tasks()) == {"a"}

    arm2 = ResultDir(tmp_path / "arm2", IDENTITY, ROUTE)
    run = TaskRun("s", "c", 1.0, retractions=3)
    arm2.save("a", run, [record("a", 0), replace(record("a", 1), native_fallback=True)])
    assert arm2.tasks() == {"a": run}
    assert arm2.records("a")["native_fallback"].to_list() == [False, True]


def test_long_context_tasks_prompts_scoring_and_registration() -> None:
    lb_doc = {
        "context": "Some long document.",
        "question": "Which option holds?",
        "choice_A": "Alpha",
        "choice_B": "Beta",
        "choice_C": "Gamma",
        "choice_D": "Delta",
        "answer": "C",
    }
    assert re.search(QUESTION_STARTS["longbench2_cot"], lb2.doc_to_text(lb_doc)) is not None
    assert re.search(QUESTION_STARTS["longbench2_mc"], lb2.doc_to_text_mc(lb_doc)) is not None
    for ans, score in (
        ("Reasoning... The correct answer is (C).", 1.0),
        ("(C)", 1.0),
        ("C", 1.0),
        ("Final answer: b", 0.0),
        ("Therefore \\boxed{C}", 1.0),
    ):
        assert lb2.process_results(lb_doc, [ans]) == {"exact_match": score}
    assert lb2.process_results_mc(lb_doc, ["C. Because the text says so"]) == {"exact_match": 1.0}
    assert lb2.process_results_mc(lb_doc, ["(B) explanation"]) == {"exact_match": 0.0}

    q_doc = {
        "article": "Once upon a time in space...",
        "question": "Who won?",
        "options": ["Alice", "Bob", "Carol", "Dave"],
        "answer": 2,
        "hard": True,
    }
    assert re.search(QUESTION_STARTS["quality_mc"], quality.doc_to_text(q_doc)) is not None
    assert quality.doc_to_target(q_doc) == "C"
    assert quality.process_results(q_doc, ["C"]) == {"exact_match": 1.0}
    assert quality.process_results(q_doc, ["(C) Carol"]) == {"exact_match": 1.0}
    assert quality.process_results(q_doc, ["B"]) == {"exact_match": 0.0}

    g_doc = {
        "problem": "There are 3 owls.",
        "question": "How many owls?",
        "solution": "So x = 3. Answer: 3.",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "Explain step by step. Answer: xxx"},
            {"role": "user", "content": "Problem: There are 3 owls. Question: How many owls?"},
        ],
    }
    assert re.search(QUESTION_STARTS["gsm_infinite_16k"], gsm_inf.doc_to_text(g_doc)) is not None
    assert gsm_inf.doc_to_target(g_doc) == "3"
    assert gsm_inf.process_results(g_doc, ["Let's add. Answer: 3."]) == {"exact_match": 1.0}
    assert gsm_inf.process_results(g_doc, ["Total is \\boxed{3}"]) == {"exact_match": 1.0}
    assert gsm_inf.process_results(g_doc, ["Answer: 4"]) == {"exact_match": 0.0}

    b_doc = {
        "input": "Mary went to the kitchen.",
        "question": "Where is Mary?",
        "target": "kitchen",
    }
    assert re.search(QUESTION_STARTS["babilong_16k"], babilong.doc_to_text(b_doc)) is not None
    for ans, score in (
        ("kitchen", 1.0),
        ("The kitchen.", 1.0),
        ("The ball is in the kitchen.\nExtra", 1.0),
        ("The ball is at the kitchen.", 1.0),
        ("The milk was in the kitchen.", 1.0),
        ("bedroom", 0.0),
    ):
        assert babilong.process_results(b_doc, [ans]) == {"exact_match": score}

    names = [task.task for task in TASKS]
    index = task_manager().task_index
    for name in names:
        assert name in index
    check(
        "qwen3-1.7b-32b",
        "kl-d2-knorm",
        ["benchmark", "--tasks", ",".join(names), "--question-handoff"],
    )
