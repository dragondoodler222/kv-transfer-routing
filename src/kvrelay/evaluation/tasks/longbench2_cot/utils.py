# LongBench-v2 filtered to <=85k chars (~11k-24k tokens) with CoT generation and letter EM.
import re
from typing import Any

# Keeps every sample (including dense prose/tables) well inside 32k context with 1024 CoT tokens.
MAX_CONTEXT_CHARS = 85_000
# Direct-MC variant needs only 16 output tokens; weights non-ASCII chars for dense CJK scripts.
MAX_MC_WEIGHTED_CHARS = 105_000
_DENSE_DOMAINS = frozenset({"Code Repository Understanding", "Long Structured Data Understanding"})

_PATTERNS = (
    re.compile(r"the\s+correct\s+answer\s+is\s*\(?([A-D])\)?", re.IGNORECASE),
    re.compile(r"(?:final\s+)?answer\s*(?:is|:)\s*\(?([A-D])\)?", re.IGNORECASE),
    re.compile(r"\\boxed\{\s*\(?([A-D])\)?\s*\}", re.IGNORECASE),
    re.compile(r"\(([A-D])\)\s*\.?\s*$"),
    re.compile(r"\b([A-D])\s*\.?\s*$"),
)


def process_docs(dataset: Any) -> Any:
    return dataset.filter(lambda doc: len(doc["context"]) <= MAX_CONTEXT_CHARS)


def _weighted_chars(text: str) -> float:
    non_ascii = sum(1 for ch in text if ord(ch) >= 128)
    return len(text) + 1.5 * non_ascii


def process_docs_mc(dataset: Any) -> Any:
    def keep(doc: dict[str, Any]) -> bool:
        ctx = doc["context"]
        if doc.get("domain") in _DENSE_DOMAINS and len(ctx) > MAX_CONTEXT_CHARS:
            return False
        return _weighted_chars(ctx) <= MAX_MC_WEIGHTED_CHARS

    return dataset.filter(keep)


def doc_to_text(doc: dict[str, Any]) -> str:
    return (
        "Please read the following text and answer the question below.\n\n"
        f"<text>\n{doc['context'].strip()}\n</text>\n\n"
        f"What is the correct answer to this question: {doc['question'].strip()}\n"
        "Choices:\n"
        f"(A) {doc['choice_A'].strip()}\n"
        f"(B) {doc['choice_B'].strip()}\n"
        f"(C) {doc['choice_C'].strip()}\n"
        f"(D) {doc['choice_D'].strip()}\n\n"
        'Think step by step briefly, then end your response with "The correct answer is (X)" '
        "where X is A, B, C, or D."
    )


def doc_to_text_mc(doc: dict[str, Any]) -> str:
    return (
        "Please read the following text and answer the question below. "
        "Only respond with the letter of the correct choice (A, B, C, or D) and nothing else.\n\n"
        f"<text>\n{doc['context'].strip()}\n</text>\n\n"
        f"What is the correct answer to this question: {doc['question'].strip()}\n"
        "Choices:\n"
        f"(A) {doc['choice_A'].strip()}\n"
        f"(B) {doc['choice_B'].strip()}\n"
        f"(C) {doc['choice_C'].strip()}\n"
        f"(D) {doc['choice_D'].strip()}\n\n"
        "Answer (A, B, C, or D):"
    )


_LEADING_CHOICE = re.compile(r"^\s*\(?([A-D])\)?(?:\b|[\.\):])", re.IGNORECASE)


def extract_choice(text: str) -> str | None:
    cleaned = text.strip()
    for pattern in _PATTERNS:
        matches = pattern.findall(cleaned)
        if matches:
            return str(matches[-1]).upper()
    return None


def extract_choice_mc(text: str) -> str | None:
    cleaned = text.strip()
    match = _LEADING_CHOICE.match(cleaned)
    if match is not None:
        return match.group(1).upper()
    return extract_choice(cleaned)


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    pred = extract_choice(results[0])
    gold = str(doc["answer"]).strip().upper()
    return {"exact_match": float(pred == gold)}


def process_results_mc(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    pred = extract_choice_mc(results[0])
    gold = str(doc["answer"]).strip().upper()
    return {"exact_match": float(pred == gold)}
