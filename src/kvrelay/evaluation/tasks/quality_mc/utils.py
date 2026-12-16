# QuALITY (emozilla/quality) full-story 4-choice MC with short decode, split into hard/easy.
import re
from typing import Any

_LETTERS = ("A", "B", "C", "D")
_PATTERNS = (
    re.compile(r"^\s*\(?([A-D])\)?(?:\b|[\.\):])", re.IGNORECASE),
    re.compile(r"(?:correct\s+|final\s+)?answer\s*(?:is|:)\s*\(?([A-D])\)?", re.IGNORECASE),
    re.compile(r"\\boxed\{\s*\(?([A-D])\)?\s*\}", re.IGNORECASE),
    re.compile(r"\(([A-D])\)"),
)


def filter_hard(dataset: Any) -> Any:
    return dataset.filter(lambda doc: bool(doc["hard"]))


def filter_easy(dataset: Any) -> Any:
    return dataset.filter(lambda doc: not bool(doc["hard"]))


def doc_to_text(doc: dict[str, Any]) -> str:
    opts = doc["options"]
    choices = "\n".join(f"({letter}) {opts[i].strip()}" for i, letter in enumerate(_LETTERS))
    return (
        "Please read the following story and answer the multiple-choice question below. "
        "Only respond with the letter of the correct choice (A, B, C, or D) and nothing else.\n\n"
        f"<story>\n{doc['article'].strip()}\n</story>\n\n"
        f"Question: {doc['question'].strip()}\n"
        f"{choices}\n\n"
        "Answer (A, B, C, or D):"
    )


def doc_to_target(doc: dict[str, Any]) -> str:
    return _LETTERS[int(doc["answer"])]


def extract_choice(text: str) -> str | None:
    cleaned = text.strip()
    for pattern in _PATTERNS:
        matches = pattern.findall(cleaned)
        if matches:
            return str(matches[0] if pattern is _PATTERNS[0] else matches[-1]).upper()
    return None


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    pred = extract_choice(results[0])
    gold = doc_to_target(doc)
    return {"exact_match": float(pred == gold)}
