# GSM-Infinite medium (16k ~11k tok, 32k ~25k tok) with CoT and integer exact match.
import re
from typing import Any

_ANSWER_PATTERNS = (
    re.compile(r"answer\s*:\s*\$?\s*(-?\d[\d,]*)", re.IGNORECASE),
    re.compile(r"\\boxed\{\s*(-?\d[\d,]*)\s*\}"),
    re.compile(r"(-?\d[\d,]*)"),
)


def doc_to_text(doc: dict[str, Any]) -> str:
    messages = doc.get("messages")
    if isinstance(messages, list) and len(messages) >= 3:
        parts = [str(m["content"]).strip() for m in messages[1:] if m.get("role") == "user"]
        if parts:
            return "\n\n".join(parts)
    return (
        "Solve the math problem step by step. End your response with 'Answer: xxx', "
        "where xxx is the integer answer.\n\n"
        f"Problem: {doc['problem'].strip()}\n\n"
        f"Question: {doc['question'].strip()}\nSolution:"
    )


def extract_int(text: str) -> int | None:
    cleaned = text.strip()
    for pattern in _ANSWER_PATTERNS:
        matches = pattern.findall(cleaned)
        if matches:
            raw = str(matches[-1]).replace(",", "")
            try:
                return int(raw)
            except ValueError:
                continue
    return None


def doc_to_target(doc: dict[str, Any]) -> str:
    gold = extract_int(str(doc["solution"]))
    if gold is None:
        raise ValueError(f"could not parse gold answer from solution: {doc['solution']!r}")
    return str(gold)


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    gold = extract_int(str(doc["solution"]))
    pred = extract_int(results[0])
    return {"exact_match": float(gold is not None and pred == gold)}
