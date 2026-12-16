# Local CoQA task keeping all annotator answers (including case-insensitive duplicates) to match
# official evaluate-v1.0.py scoring; lm-eval's built-in task deduplicates them.
import re
import string
from collections import Counter
from itertools import zip_longest
from typing import Any

_PUNCTUATION = set(string.punctuation)


def doc_to_text(doc: dict[str, Any]) -> str:
    text = doc["story"] + "\n\n"
    for question, answer in zip_longest(
        doc["questions"]["input_text"], doc["answers"]["input_text"][:-1]
    ):
        text += f"Q: {question}\n\n" + (f"A: {answer}\n\n" if answer is not None else "A:")
    return text


def doc_to_target(doc: dict[str, Any]) -> list[str]:
    turn = len(doc["questions"]["input_text"]) - 1
    answers = [doc["answers"]["input_text"][turn]]
    for alternative in (doc.get("additional_answers") or {}).values():
        answers.append(alternative["input_text"][turn])
    return answers


def _normalize(text: str) -> str:
    text = "".join(ch for ch in text.lower() if ch not in _PUNCTUATION)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def _exact(gold: str, pred: str) -> float:
    return float(_normalize(gold) == _normalize(pred))


def _f1(gold: str, pred: str) -> float:
    gold_tokens, pred_tokens = _normalize(gold).split(), _normalize(pred).split()
    if not gold_tokens or not pred_tokens:
        return float(gold_tokens == pred_tokens)
    same = sum((Counter(gold_tokens) & Counter(pred_tokens)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred_tokens), same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


# Official CoQA leave-one-out scoring: average max match over each gold-minus-one subset.
def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    golds = doc_to_target(doc)
    pred = results[0].strip().split("\n")[0]
    groups = [golds[:i] + golds[i + 1 :] for i in range(len(golds))] if len(golds) > 1 else [golds]
    em_total = 0.0
    f1_total = 0.0
    for group in groups:
        em_total += max(_exact(g, pred) for g in group)
        f1_total += max(_f1(g, pred) for g in group)
    return {
        "em": em_total / len(groups),
        "f1": f1_total / len(groups),
    }
