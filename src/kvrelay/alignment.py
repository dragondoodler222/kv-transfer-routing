# Cross-family token alignment based on HeteroFold (arXiv 2609.32259): matches tokens by character
# end offset. Kept torch- and tokenizer-free so cluster messages can import TokenAlignment cheaply.

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass


# Target computes `head` leading tokens natively, then maps each position from `source[i]`.
# Decode workers only need `source_digest` (not the full source token list) for cache namespacing.
@dataclass(frozen=True)
class TokenAlignment:
    source: tuple[int, ...]
    ncaptured_tokens: int
    head: int
    indices: tuple[int, ...]
    source_digest: str | None = None

    @property
    def length(self) -> int:
        return self.head + len(self.indices)

    def check(self, prompt_length: int) -> None:
        if self.ncaptured_tokens <= 0 or (
            self.source_digest is None and self.ncaptured_tokens > len(self.source)
        ):
            raise ValueError("a transfer must capture some of its source prompt")
        if not 0 < self.length < prompt_length:
            raise ValueError("a transfer must map at least one token and compute one")
        if self.head < 0 or not self.indices:
            raise ValueError("a transfer needs a source index for each mapped position")
        if not all(type(i) is int for i in self.indices):
            raise ValueError("source indices must be integers")
        low, high = min(self.indices), max(self.indices)
        if low < 0 or high >= self.ncaptured_tokens:
            raise ValueError("source indices must be captured")

    @staticmethod
    def tokens_digest(tokens: Sequence[int]) -> str:
        return hashlib.blake2b(",".join(map(str, tokens)).encode(), digest_size=16).hexdigest()

    def captured_digest(self) -> str:
        if self.source_digest is not None:
            return self.source_digest
        return TokenAlignment.tokens_digest(self.source[: self.ncaptured_tokens])

    def stripped_source(self) -> "TokenAlignment":
        if self.source_digest is not None and not self.source:
            return self
        return TokenAlignment(
            (),
            self.ncaptured_tokens,
            self.head,
            self.indices,
            source_digest=self.captured_digest(),
        )

    @staticmethod
    def identity(prompt: Sequence[int], length: int) -> "TokenAlignment":
        if not 0 <= length <= len(prompt):
            raise ValueError(f"can't transfer {length} tokens of a {len(prompt)}-token prompt")
        return TokenAlignment(tuple(prompt[:length]), length, 0, tuple(range(length)))


# When multiple source tokens end at one character (multi-byte splits), pair the last one.
def exact_pairs(
    source_ends: Sequence[int | None], target_ends: Sequence[int | None]
) -> list[tuple[int, int]]:
    by_end: dict[int, int] = {}
    for i, end in enumerate(source_ends):
        if end is not None:
            by_end[end] = i
    pairs: list[tuple[int, int]] = []
    for j, end in enumerate(target_ends):
        if end is not None and end in by_end:
            pairs.append((by_end[end], j))
    return pairs


# Captures the source prefix up to the first token ending past `target_ends` (so opening
# special tokens with None ends are included) and maps each target token to the latest match.
def capture(
    source_ends: Sequence[int | None], target_ends: Sequence[int | None]
) -> tuple[int, list[int]]:
    cut = max((end for end in target_ends if end is not None), default=0)
    captured = first_ending_past(source_ends, cut)
    source_of_target = {j: i for i, j in exact_pairs(source_ends[:captured], target_ends)}
    indices: list[int] = []
    latest = 0
    for j in range(len(target_ends)):
        latest = source_of_target.get(j, latest)
        indices.append(latest)
    return captured, indices


# First index with end > offset (or len if none). Uses a linear scan because special tokens anywhere
# in the sequence have None ends.
def first_ending_past(token_ends: Sequence[int | None], offset: int) -> int:
    for j, end in enumerate(token_ends):
        if end is not None and end > offset:
            return j
    return len(token_ends)


def ends(offsets: Sequence[tuple[int, int]]) -> list[int | None]:
    return [end if end > start else None for start, end in offsets]
