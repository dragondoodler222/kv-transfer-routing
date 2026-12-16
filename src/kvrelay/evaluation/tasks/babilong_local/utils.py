# BABILong multi-hop (qa2 + qa3) at 16k and 32k context with short-decode exact match.
import re
import string
from typing import Any

# Caps 32k split below 32,768 Qwen3 tokens with headroom for the chat template and answer.
MAX_32K_CHARS = 119_000
_PUNCTUATION = set(string.punctuation)
_PREFIX_RE = re.compile(
    r"^(?:answer\s*:\s*)?(?:the\s+\w+\s+(?:is|was)\s+)?(?:(?:in|at)\s+)?(?:the\s+)?"
)


def filter_32k(dataset: Any) -> Any:
    return dataset.filter(lambda doc: len(doc["input"]) <= MAX_32K_CHARS)


def doc_to_text(doc: dict[str, Any]) -> str:
    return (
        "I will give you context with facts about locations and actions of different people "
        "hidden in unrelated text, followed by a question. Answer the question based only on "
        "the facts in the context. Only give me the location name and do not output any other "
        "words.\n\n"
        f"Context:\n{doc['input'].strip()}\n\n"
        f"Question: {doc['question'].strip()}\n"
        "Answer only with the location name:"
    )


def normalize_answer(text: str) -> str:
    line = text.strip().splitlines()[0] if text.strip() else ""
    lowered = line.lower().strip()
    lowered = _PREFIX_RE.sub("", lowered)
    stripped = "".join(ch for ch in lowered if ch not in _PUNCTUATION)
    return " ".join(stripped.split())


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    pred = normalize_answer(results[0])
    gold = normalize_answer(str(doc["target"]))
    return {"exact_match": float(pred == gold)}
