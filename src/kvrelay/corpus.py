# Corpora: deterministic streams of prompt token ids for fitting and training mappers and for
# building serving and capture prompts. A pooled corpus holds 1 in HELD_SHARE of its items apart
# for held-out evaluation. A corpus's identity is its metadata, so every string it reports and
# every random draw it makes stays fixed once results depend on it.

import hashlib
import math
import random
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Literal, Protocol, cast, runtime_checkable

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

HELD_SHARE = 16
# Longest continuation a multi-turn PromptText carries after its prompt.
AFTER_TOKENS = 1_024

type Pool = Literal["train", "held"]
type Messages = list[dict[str, str]]
type Streams = tuple[Iterator[list[int]], Iterator[list[int]]]


class PromptText(list[int]):
    """Prompt token ids, with an optional given continuation and its per-token loss mask."""

    def __init__(
        self,
        prompt: Sequence[int],
        after: Sequence[int] = (),
        scored: Sequence[bool] | None = None,
    ) -> None:
        super().__init__(prompt)
        self.after = list(after)
        self.scored = None if scored is None else list(scored)


@runtime_checkable
class Corpus(Protocol):
    @property
    def name(self) -> str: ...

    def metadata(self) -> dict[str, str]: ...

    def prompts(self, tokenizer: "PreTrainedTokenizerBase") -> Iterator[list[int]]: ...

    # Training and held-out streams. A corpus with no held pool returns one iterator twice, so
    # held-out prompts follow the training ones.
    def streams(self, tokenizer: "PreTrainedTokenizerBase") -> Streams: ...

    # Each dataset read, and whether this corpus keeps its held-out items apart.
    def datasets(self) -> dict[str, bool]: ...


# SHA-256 because Python's hash() is salted per process.
def in_pool(pool: Pool, key: str) -> bool:
    digest = hashlib.sha256(key.encode()).digest()
    held = int.from_bytes(digest[:8], "big") % HELD_SHARE == 0
    return held == (pool == "held")


def pool_random(name: str, pool: Pool) -> random.Random:
    return random.Random(f"{name}-held-0" if pool == "held" else f"{name}-0")


def encode(
    tokenizer: "PreTrainedTokenizerBase", text: str, *, special_tokens: bool = True
) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=special_tokens)  # pyright: ignore[reportUnknownMemberType]  # transformers stubs use **kwargs: Unknown


def _chat_template(
    tokenizer: "PreTrainedTokenizerBase", messages: Messages, *, answer_started: bool = False
) -> str:
    text = tokenizer.apply_chat_template(  # pyright: ignore[reportUnknownMemberType]  # transformers stubs use **kwargs: Unknown
        messages,
        tokenize=False,
        add_generation_prompt=not answer_started,
        continue_final_message=answer_started,
        enable_thinking=False,
    )
    return cast(str, text)


# The chat template adds opening special tokens itself, so encoding adds none.
# `answer_started` leaves the last assistant message open for the model to continue.
def render_chat(
    tokenizer: "PreTrainedTokenizerBase", messages: Messages, answer_started: bool = False
) -> list[int]:
    return encode(
        tokenizer,
        _chat_template(tokenizer, messages, answer_started=answer_started),
        special_tokens=False,
    )


# Template tokens between an assistant's answer and the next user message, and between that
# message and the next answer. A multi-turn PromptText's continuation joins its turns with them.
def turn_separators(tokenizer: "PreTrainedTokenizerBase") -> tuple[list[int], list[int]]:
    chat = _chat_template(
        tokenizer,
        [
            {"role": "user", "content": "__P__"},
            {"role": "assistant", "content": "__A__"},
            {"role": "user", "content": "__Q__"},
        ],
    )
    between, close = chat.split("__A__", 1)[1].split("__Q__", 1)
    return (
        encode(tokenizer, between, special_tokens=False),
        encode(tokenizer, close, special_tokens=False),
    )


# Token counts of repeated texts, such as passages drawn many times into long prompts.
class TokenLengths:
    def __init__(self, tokenizer: "PreTrainedTokenizerBase", special_tokens: bool) -> None:
        self.tokenizer, self.special_tokens = tokenizer, special_tokens
        self.lengths: dict[str, int] = {}

    def __call__(self, text: str) -> int:
        if text not in self.lengths:
            self.lengths[text] = len(
                encode(self.tokenizer, text, special_tokens=self.special_tokens)
            )
        return self.lengths[text]


def _merged_datasets(parts: Iterable[Corpus]) -> dict[str, bool]:
    result: dict[str, bool] = {}
    for part in parts:
        for dataset, apart in part.datasets().items():
            result[dataset] = result.get(dataset, True) and apart
    return result


# Without shares, every part gets equal tokens and the mixture ends when a part runs out. With
# shares, parts get prompts in proportion to them, so long prompts aren't diluted in per-prompt
# gradients, and a part that runs out drops out.
class CorpusMixture:
    def __init__(
        self,
        parts: Sequence[Corpus],
        name: str | None = None,
        shares: Sequence[float] | None = None,
    ) -> None:
        if not parts:
            raise ValueError("CorpusMixture needs at least one part")
        if shares is not None and len(shares) != len(parts):
            raise ValueError(f"{len(shares)} shares for {len(parts)} parts")
        self.parts, self._name = list(parts), name
        self.shares = None if shares is None else [float(share) for share in shares]
        if self.shares is not None and any(
            not math.isfinite(share) or share <= 0.0 for share in self.shares
        ):
            raise ValueError(f"CorpusMixture shares must be finite and positive: {self.shares}")

    @property
    def name(self) -> str:
        return self._name if self._name is not None else "+".join(p.name for p in self.parts)

    def metadata(self) -> dict[str, str]:
        if self.shares is None:
            result = {"shares": "equal tokens"}
        else:
            named = zip(self.parts, self.shares, strict=True)
            result = {"shares": "prompt " + ",".join(f"{p.name}:{w:g}" for p, w in named)}
        for part in self.parts:
            for key, value in part.metadata().items():
                result[f"{part.name}.{key}"] = value
        return result

    def prompts(self, tokenizer: "PreTrainedTokenizerBase") -> Iterator[list[int]]:
        return self.streams(tokenizer)[0]

    def streams(self, tokenizer: "PreTrainedTokenizerBase") -> Streams:
        pairs = [part.streams(tokenizer) for part in self.parts]
        mixed = self._mix([train for train, _ in pairs])
        if all(train is held for train, held in pairs):
            return mixed, mixed
        return mixed, self._mix([held for _, held in pairs])

    def datasets(self) -> dict[str, bool]:
        return _merged_datasets(self.parts)

    def _mix(self, streams: list[Iterator[list[int]]]) -> Iterator[list[int]]:
        if self.shares is None:
            return _mix_tokens(streams)
        return _mix_prompts(streams, self.shares)


def _mix_tokens(streams: list[Iterator[list[int]]]) -> Iterator[list[int]]:
    tokens = [0] * len(streams)
    while True:
        fewest = tokens.index(min(tokens))
        ids = next(streams[fewest], None)
        if ids is None:
            return
        tokens[fewest] += len(ids)
        yield ids


def _mix_prompts(streams: list[Iterator[list[int]]], shares: list[float]) -> Iterator[list[int]]:
    active = list(range(len(streams)))
    counts = [0] * len(streams)
    while active:
        behind = min(active, key=lambda i: counts[i] / shares[i])
        ids = next(streams[behind], None)
        if ids is None:
            active.remove(behind)
            continue
        counts[behind] += 1
        yield ids


# A corpus without the prompts `keep` rejects. `note` joins the inner corpus's metadata and says
# what was dropped.
class FilteredCorpus:
    def __init__(
        self,
        inner: Corpus,
        keep: Callable[[list[int], "PreTrainedTokenizerBase"], bool],
        note: dict[str, str],
        name: str | None = None,
    ) -> None:
        self.inner, self.keep, self.note = inner, keep, note
        self._name = inner.name if name is None else name

    @property
    def name(self) -> str:
        return self._name

    def metadata(self) -> dict[str, str]:
        return self.inner.metadata() | self.note

    def prompts(self, tokenizer: "PreTrainedTokenizerBase") -> Iterator[list[int]]:
        return self.streams(tokenizer)[0]

    def streams(self, tokenizer: "PreTrainedTokenizerBase") -> Streams:
        train, held = self.inner.streams(tokenizer)
        if train is held:
            kept = self._filter(train, tokenizer)
            return kept, kept
        return self._filter(train, tokenizer), self._filter(held, tokenizer)

    def datasets(self) -> dict[str, bool]:
        return self.inner.datasets()

    def _filter(
        self, stream: Iterator[list[int]], tokenizer: "PreTrainedTokenizerBase"
    ) -> Iterator[list[int]]:
        return (ids for ids in stream if self.keep(ids, tokenizer))


def length_bounded(inner: Corpus, shortest: int, longest: int, suffix: str = "") -> FilteredCorpus:
    return FilteredCorpus(
        inner,
        lambda ids, _: shortest <= len(ids) <= longest,
        {"length_bounds": f"{shortest}..{longest}"},
        f"{inner.name}{suffix}",
    )


# Datasets shared by two corpora where at least one doesn't keep held-out items apart.
def shared_streams(first: Corpus, second: Corpus) -> set[str]:
    ours, theirs = first.datasets(), second.datasets()
    shared: set[str] = set()
    for dataset in ours.keys() & theirs.keys():
        if not (ours[dataset] and theirs[dataset]):
            shared.add(dataset)
    return shared


# Sequential (training prompts, held-out prompts) splits from one pass over a corpus's streams.
# Each split takes training prompts until it reaches its token budget, then its held-out count,
# dropping held-out prompts that repeat its training prompts.
def take_splits(
    corpus: Corpus, tokenizer: "PreTrainedTokenizerBase", budgets: list[tuple[int, int]]
) -> list[tuple[list[list[int]], list[list[int]]]]:
    training, held_out_stream = corpus.streams(tokenizer)
    result: list[tuple[list[list[int]], list[list[int]]]] = []
    for tokens, held_out in budgets:
        prompts = holding(training, tokens)
        if prompts is None:
            raise SystemExit(f"{corpus.name} ran out before {tokens} training tokens")
        seen = {tuple(ids) for ids in prompts}
        rest: list[list[int]] = []
        # Checking before reading keeps held_out=0 from pulling on an endless stream.
        while len(rest) < held_out:
            ids = next(held_out_stream, None)
            if ids is None:
                break
            rest.append(ids)
        if len(rest) < held_out:
            raise SystemExit(f"{corpus.name} ran out before {held_out} held-out prompts")
        unseen = [ids for ids in rest if tuple(ids) not in seen]
        result.append((prompts, unseen))
    return result


# The first items whose sizes reach `tokens`, or None if the items run out first.
def holding[T](items: Iterable[T], tokens: int, size: Callable[[T], int] = len) -> list[T] | None:
    taken: list[T] = []
    total = 0
    if tokens <= 0:
        return taken
    for item in items:
        taken.append(item)
        total += size(item)
        if total >= tokens:
            return taken
    return None


# Concatenates prompts and cuts them into pieces of exactly `tokens`.
def packed(prompts: Iterator[list[int]], tokens: int) -> Iterator[list[int]]:
    while True:
        ids: list[int] = []
        while len(ids) < tokens:
            more = next(prompts, None)
            if more is None:
                return
            ids += more
        yield ids[:tokens]
