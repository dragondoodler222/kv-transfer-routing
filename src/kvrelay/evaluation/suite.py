# Benchmark task descriptor and metric definitions shared between evaluation and experiment configs.

from dataclasses import dataclass
from enum import StrEnum


# String values are lm-eval-harness sample metric keys.
class Metric(StrEnum):
    # Multiple-choice accuracy from raw summed choice log-likelihoods.
    ACC = "acc"
    # Multiple-choice accuracy with each choice's log-likelihood divided by character length.
    ACC_NORM = "acc_norm"
    # Exact string match on the extracted answer (e.g. GSM8K).
    EXACT_MATCH = "exact_match"
    # Token-level bag-of-words F1 used by LongBench QA tasks.
    QA_F1 = "qa_f1_score"
    # Token-level F1 used by SQuAD/CoQA tasks.
    F1 = "f1"

    @property
    def generative(self) -> bool:
        return self in (Metric.EXACT_MATCH, Metric.QA_F1, Metric.F1)


@dataclass(frozen=True, slots=True)
class Benchmark:
    task: str
    metric: Metric
    num_fewshot: int = 0
    limit: int | None = None
    filter: str = "none"
    max_gen_toks: int | None = None
    chat: bool = False
    # Target computes natively from this regex's last match onward (kvrelay.text.native_tokens).
    native_from: str | None = None
