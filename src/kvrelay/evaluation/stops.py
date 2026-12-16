# Early-stop predicate for text-level stop strings (e.g. "\n\n" or "Question:") that terminate
# generation before EOS. Because BPE tokens can split or merge across a stop string, checking on
# every decode step normally requires decoding to text, so this filters steps by the last token ID
# first (lm-eval still trims the final output at the first stop string afterwards).

from typing import Protocol, cast, runtime_checkable
from weakref import WeakKeyDictionary


@runtime_checkable
class Decoder(Protocol):
    def __len__(self) -> int: ...
    def encode(self, text: str, /, *, add_special_tokens: bool = ...) -> list[int]: ...
    def decode(self, ids: list[int], /, *, skip_special_tokens: bool = ...) -> str | list[str]: ...
    def batch_decode(self, rows: list[list[int]], /) -> list[str]: ...


class StopStrings:
    def __init__(self, tokenizer: Decoder, stops: tuple[str, ...]) -> None:
        self.tokenizer, self.stops = tokenizer, stops
        self.lookback = 0
        self.triggers: frozenset[int] | None = None
        if not stops:
            return
        # Bound lookback by max(encoded tokens + 2, UTF-8 byte length) so stop strings split
        # differently in context or emitted byte-by-byte are still caught.
        counted = max(len(tokenizer.encode(s, add_special_tokens=False)) for s in stops) + 2
        self.lookback = max(counted, max(len(s.encode("utf-8")) for s in stops))
        # An empty stop string matches as soon as anything is generated.
        if all(stops) and all(stop[-1].isascii() for stop in stops):
            self.triggers = _trigger_tokens(tokenizer, frozenset(stop[-1] for stop in stops))

    def __call__(self, tokens: list[int]) -> bool:
        if not self.stops or not tokens:
            return False
        if self.triggers is not None and tokens[-1] not in self.triggers:
            return False
        tail = cast(str, self.tokenizer.decode(tokens[-self.lookback :], skip_special_tokens=False))
        return any(stop in tail for stop in self.stops)


_TRIGGER_CACHE: WeakKeyDictionary[Decoder, dict[frozenset[str], frozenset[int]]] = (
    WeakKeyDictionary()
)


# Cache vocab tokens containing any stop's last char (ASCII only, since multi-byte chars can split
# across tokens) to avoid decoding the ~150k vocab per request.
def _trigger_tokens(tokenizer: Decoder, last: frozenset[str]) -> frozenset[int]:
    try:
        per_tokenizer = _TRIGGER_CACHE.setdefault(tokenizer, {})
    except TypeError:
        per_tokenizer = None
    if per_tokenizer is not None and last in per_tokenizer:
        return per_tokenizer[last]
    texts = tokenizer.batch_decode([[i] for i in range(len(tokenizer))])
    triggers = frozenset(i for i, text in enumerate(texts) if any(char in text for char in last))
    if per_tokenizer is not None:
        per_tokenizer[last] = triggers
    return triggers
