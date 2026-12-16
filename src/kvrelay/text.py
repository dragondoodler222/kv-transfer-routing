# Per-model tokenization, chat template rendering, native suffix detection, and transfer alignment.

import json
import re
from dataclasses import dataclass
from functools import cached_property
from typing import Any, cast
from weakref import WeakKeyDictionary

from transformers import PreTrainedTokenizerBase

from kvrelay.alignment import TokenAlignment, capture, ends, exact_pairs, first_ending_past

# Unrendered chats travel as NUL-delimited JSON so prompt hashes are model-independent.
CHAT = "\0"


# Serialize `thinking` only when True so non-thinking benchmark prompt hashes stay stable.
def chat_text(
    messages: list[dict[str, Any]], generation_prompt: bool = True, thinking: bool = False
) -> str:
    chat: dict[str, Any] = {"messages": messages, "generation_prompt": generation_prompt}
    if thinking:
        chat["thinking"] = True
    return CHAT + json.dumps(chat) + CHAT


def is_chat(text: str) -> bool:
    return text.startswith(CHAT)


def _split_chat(text: str) -> tuple[dict[str, Any], str]:
    end = text.index(CHAT, 1)
    return json.loads(text[1:end]), text[end + 1 :]


class ModelText:
    def __init__(self, tokenizer: PreTrainedTokenizerBase, eos_ids: list[int]) -> None:
        self.tokenizer = tokenizer
        self.eos_ids = eos_ids
        # Some tokenizers omit BOS on encode("", add_special_tokens=True) while their chat
        # template emits it, falling back to bos_token_id.
        self.start: list[int] = tokenizer.encode("", add_special_tokens=True)
        bos = tokenizer.bos_token_id
        if not self.start and isinstance(bos, int):
            self.start = [bos]
        self._matches: WeakKeyDictionary[ModelText, bool] = WeakKeyDictionary()

    @property
    def name(self) -> str:
        return self.tokenizer.name_or_path

    # Special-token-preserving EOS string for lm-eval stop strings (`decode` strips specials).
    @property
    def eot_text(self) -> str:
        token_id = self.tokenizer.eos_token_id
        if not isinstance(token_id, int):
            raise ValueError("tokenizer needs a single EOS token id")
        return cast(str, self.tokenizer.decode([token_id]))

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    @cached_property
    def _vocab(self) -> dict[str, int]:
        return self.tokenizer.get_vocab()

    def tokens_match(self, other: "ModelText") -> bool:
        if self.tokenizer is other.tokenizer:
            return True
        cached = self._matches.get(other)
        if cached is not None:
            return cached
        matched = self.start == other.start and self._vocab == other._vocab
        self._matches[other] = matched
        return matched

    def decode(self, ids: list[int]) -> str:
        return cast(str, self.tokenizer.decode(ids, skip_special_tokens=True))

    # Strips opening special tokens but keeps chat-template specials for cross-model alignment.
    def prompt_text(self, ids: list[int]) -> str:
        start = len(self.start) if ids[: len(self.start)] == self.start else 0
        text = self.tokenizer.decode(
            ids[start:], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        return cast(str, text)

    def render(self, text: str) -> str:
        if not is_chat(text):
            return text
        chat, rest = _split_chat(text)
        thinking = chat.get("thinking", False)
        return self.chat(chat["messages"], chat["generation_prompt"], thinking) + rest

    # Thinking defaults off so it does not consume the answer token budget.
    def chat(
        self, messages: list[dict[str, Any]], generation_prompt: bool = True, thinking: bool = False
    ) -> str:
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=generation_prompt,
            continue_final_message=not generation_prompt,
            enable_thinking=thinking,
        )
        return cast(str, text)

    # Finds chat template prefix/suffix around message content via a collision-free placeholder.
    def _around(
        self, messages: list[dict[str, Any]], generation_prompt: bool, thinking: bool
    ) -> tuple[str, str]:
        if not messages:
            raise ValueError("a chat needs at least one message")
        marker = "{content}"
        while any(marker in str(message.get("content", "")) for message in messages):
            marker = "{" + marker + "}"
        first = [{**messages[0], "content": marker}, *messages[1:]]
        before, after = _split_at(self.chat(first, generation_prompt, thinking), marker)
        if len(messages) > 1:
            last = [*messages[:-1], {**messages[-1], "content": marker}]
            after = _split_at(self.chat(last, generation_prompt, thinking), marker)[1]
        return before, after

    # Trailing template tokens opening the assistant turn (empty when continued or non-generating).
    def chat_suffix(self, text: str) -> list[int]:
        thinking = False
        if is_chat(text):
            chat, rest = _split_chat(text)
            if rest or not chat["generation_prompt"]:
                return []
            thinking = chat.get("thinking", False)
        return self.encode(self._around([{"role": "user", "content": ""}], True, thinking)[1])

    def prompt(self, text: str, cache: dict[str, list[int]] | None = None) -> list[int]:
        ids = None if cache is None else cache.get(text)
        if ids is None:
            ids = self.encode(self.render(text))
            if ids[: len(self.start)] != self.start:
                ids = self.start + ids
            if cache is not None:
                cache[text] = ids
        return list(ids)

    def _rendered_ends(self, rendered: str) -> tuple[list[int], list[int | None]]:
        encoding = self.tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        ids = cast(list[int], encoding["input_ids"])
        token_ends = ends(cast(list[tuple[int, int]], encoding["offset_mapping"]))
        if ids[: len(self.start)] == self.start:
            return ids, token_ends
        return self.start + ids, [None] * len(self.start) + token_ends

    def content(self, text: str, rendered: str | None = None) -> tuple[int, int]:
        rendered = self.render(text) if rendered is None else rendered
        if not is_chat(text):
            return 0, len(rendered)
        chat, rest = _split_chat(text)
        before, after = self._around(
            chat["messages"], chat["generation_prompt"], chat.get("thinking", False)
        )
        return len(before), len(rendered) - len(after) - len(rest)

    # Matches lm-eval's TemplateLM._encode_pair: moves trailing context whitespace to continuation.
    def prompt_pair(
        self, context: str, continuation: str, cache: dict[str, list[int]] | None = None
    ) -> tuple[list[int], list[int]]:
        if not context:
            raise ValueError("an empty context isn't supported")
        spaces = len(context) - len(context.rstrip())
        if spaces:
            context, continuation = context[:-spaces], context[-spaces:] + continuation
        head = self.prompt(context, cache)
        if not head:
            raise ValueError("the context has no tokens to score the continuation from")
        return head, self.prompt(context + continuation, cache)[len(head) :]


@dataclass(frozen=True)
class Paired:
    source: list[int]
    target: list[int]
    source_ends: list[int | None]
    target_ends: list[int | None]
    text: str

    @property
    def head(self) -> int:
        return first_ending_past(self.target_ends, 0)

    def pairs(self) -> list[tuple[int, int]]:
        return exact_pairs(self.source_ends, self.target_ends)

    def transfer(self, length: int) -> TokenAlignment | None:
        if not 0 <= length <= len(self.target_ends):
            raise ValueError(
                f"can't transfer {length} tokens of a {len(self.target_ends)}-token prompt"
            )
        return _align_span(self.source, self.source_ends, self.target_ends, self.head, length)


# Refuse double opening special tokens: the second copy would decode as text and be mapped.
def pair(source: ModelText, target: ModelText, ids: list[int]) -> Paired:
    opening = len(target.start)
    first = ids[:opening]
    second = ids[opening : 2 * opening]
    if opening and first == target.start and second == target.start:
        raise ValueError("the prompt opens with the target's special tokens twice")
    text = target.prompt_text(ids)
    target_ids, target_ends = target._rendered_ends(text)
    source_ids, source_ends = source._rendered_ends(text)
    return Paired(source_ids, target_ids, source_ends, target_ends, text)


def _split_at(text: str, marker: str) -> tuple[str, str]:
    parts = text.split(marker)
    if len(parts) != 2:
        raise ValueError("the chat template doesn't write a message's content exactly once")
    return parts[0], parts[1]


# Trailing target tokens computed natively: at least one (for last-token logits), the target's
# chat suffix (always recomputed on chat prompts, even for same-tokenizer pairs), and anything from
# the last `native_from` match in rendered `stripped` (without moved whitespace).
def native_tokens(
    text: ModelText,
    stripped: str,
    ids: list[int],
    chat: bool,
    native_from: str | None,
) -> int:
    suffix = text.chat_suffix(stripped) if chat else []
    if suffix and ids[-len(suffix) :] != suffix:
        raise ValueError("prompt doesn't end with the tokens the target should compute")
    count = len(suffix)
    if native_from is not None:
        rendered = text.render(stripped)
        start = -1
        for match in re.finditer(native_from, rendered):
            start = match.start()
        if start < 0:
            raise ValueError(f"prompt has no {native_from!r} to hand off at")
        prompt, token_ends = text._rendered_ends(rendered)
        if prompt != ids:
            raise ValueError("a prompt's ids aren't its text's")
        # Include straddling token. If none ends by `start`, hand the whole prompt to target.
        past = first_ending_past(token_ends, start)
        handoff = len(token_ends) - past
        if all(end is None for end in token_ends[:past]):
            handoff = len(token_ends)
        count = max(count, handoff)
    return max(1, count)


def _align_span(
    source_ids: list[int],
    source_ends: list[int | None],
    target_ends: list[int | None],
    head: int,
    length: int,
    native: list[int] | None = None,
) -> TokenAlignment | None:
    if head >= length:
        return None
    captured, indices = capture(source_ends, target_ends[head:length])
    if all(e is None for e in source_ends[:captured]):
        return None
    prompt = (
        native if native is not None and native[:captured] == source_ids[:captured] else source_ids
    )
    return TokenAlignment(tuple(prompt), captured, head, tuple(indices))


# Cross-tokenizer transfer alignment: target computes leading specials and its opening chat
# template (`[0, head)`) natively. The source reads `rendered[start:end]` (the inner message span,
# which in multi-turn chats still includes intermediate target turn markers) as plain text,
# reusing `native` only when its prefix matches verbatim. Same-tokenizer pairs skip this and use
# `TokenAlignment.identity` (transferring the opening chat prefix and keeping only
# `native_tokens` native).
def transfer_alignment(
    source: ModelText, target: ModelText, context: str, native: list[int] | None, prefilled: int
) -> TokenAlignment | None:
    rendered = target.render(context)
    token_ends = target._rendered_ends(rendered)[1]
    if not 0 <= prefilled <= len(token_ends):
        raise ValueError(f"can't transfer {prefilled} tokens of a {len(token_ends)}-token prompt")
    start, end = target.content(context, rendered)
    head = first_ending_past(token_ends, start)
    if head >= prefilled:
        return None
    relative: list[int | None] = [None] * head + [
        None if e is None else e - start for e in token_ends[head:prefilled]
    ]
    plain, source_ends = source._rendered_ends(rendered[start:end])
    return _align_span(plain, source_ends, relative, head, prefilled, native)
