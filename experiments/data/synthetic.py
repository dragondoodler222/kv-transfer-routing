# d2's generated families: prompts over items Qwen3-32B wrote and Qwen3-1.7B's own sampled text,
# rendered with dev-protocol's d2 templates. d3's short mix reads the same items.

import hashlib
import json
import random
from collections.abc import Iterator
from functools import cache
from typing import TYPE_CHECKING, Any

from experiments.config import ARTIFACTS
from experiments.data.corpora import LETTERS, MAX_TOKENS, PromptFormat
from kvrelay.corpus import Pool, encode, in_pool, render_chat

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

FILES: tuple[tuple[str, str], ...] = (
    (
        "synthetic/synthetic-t1.0-p0.95-ngram13-735c0ec61a.jsonl",
        "e973c4436e617d2cf8df86b414b1bd923f181b16a7972f8fd639ff2ac357432a",
    ),
    (
        "synthetic/synthetic-extra-4f1c403543.jsonl",
        "651560eec3258a39e8a5223ae751148d8d82f3b3805d2a70474b2de92c7ebbf4",
    ),
)

type Item = dict[str, Any]


@cache
def synthetic_items() -> dict[str, list[Item]]:
    families: dict[str, list[Item]] = {}
    for rel_path, expected in FILES:
        path = ARTIFACTS / rel_path
        if not path.exists():
            raise SystemExit(f"missing d2 synthetic items at {path}")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise SystemExit(f"{path} digest mismatch for d2 synthetic items")
        for line in raw.decode().splitlines():
            item = json.loads(line)
            families.setdefault(item["family"], []).append(item)
    return families


def lettered(options: list[str], parens: bool) -> str:
    return "\n".join(
        f"({LETTERS[i]}) {o}" if parens else f"{LETTERS[i]}. {o}" for i, o in enumerate(options)
    )


def _user_turn(tokenizer: "PreTrainedTokenizerBase", content: str) -> list[int]:
    return render_chat(tokenizer, [{"role": "user", "content": content}])


# Shots come from the item's own pool. d2 iterates once (`repeat=False`); d3 reshuffles forever.
class SyntheticFormat(PromptFormat):
    sources = tuple((path, digest[:16]) for path, digest in FILES)
    held_items = "items"
    family: str

    def __init__(self, *, repeat: bool = False) -> None:
        self.repeat = repeat

    def build(
        self, tokenizer: "PreTrainedTokenizerBase", rng: random.Random, pool: Pool
    ) -> Iterator[list[int]]:
        items = [
            it
            for it in synthetic_items()[self.family]
            if in_pool(pool, json.dumps(it, sort_keys=True))
        ]
        order = list(items)
        while True:
            rng.shuffle(order)
            for item in order:
                yield from self.render_item(tokenizer, item, items, rng)
            if not self.repeat:
                return

    def render_item(
        self,
        tokenizer: "PreTrainedTokenizerBase",
        item: Item,
        items: list[Item],
        rng: random.Random,
    ) -> Iterator[list[int]]:
        raise NotImplementedError


class SyntheticMath(SyntheticFormat):
    name, family = "s-math", "math"
    ask = "Solve this step by step."
    SHAPES = (
        ("Q: {p}\nA: {s} The answer is {a}.\n\n", "Q: {p}\nA:"),
        ("Problem: {p}\nSolution: {s}\nFinal answer: {a}\n\n", "Problem: {p}\nSolution:"),
        (
            "Question: {p}\nAnswer: Let's think step by step. {s} The answer is {a}.\n\n",
            "Question: {p}\nAnswer: Let's think step by step.",
        ),
    )

    def render_item(
        self,
        tokenizer: "PreTrainedTokenizerBase",
        item: Item,
        items: list[Item],
        rng: random.Random,
    ) -> Iterator[list[int]]:
        if rng.random() < 0.25:
            yield _user_turn(tokenizer, f"{item['problem']}\n\n{self.ask}")
            return
        shot, last = rng.choice(self.SHAPES)
        drawn = rng.sample(items, min(9, len(items)))
        shots = [i for i in drawn if i is not item][: rng.randint(2, min(8, len(drawn) - 1))]
        text = "".join(
            shot.format(p=i["problem"], s=" ".join(i["solution"].split()), a=i["answer"])
            for i in shots
        )
        yield encode(tokenizer, text + last.format(p=item["problem"]))


class SyntheticChoice(SyntheticFormat):
    name, family = "s-mc", "mc"
    cot = False

    def render_item(
        self,
        tokenizer: "PreTrainedTokenizerBase",
        item: Item,
        items: list[Item],
        rng: random.Random,
    ) -> Iterator[list[int]]:
        parens = rng.random() < 0.5
        if rng.random() < 0.25:
            ask = (
                "Think it through, then end with 'The answer is (X)'."
                if self.cot
                else "Reply with the letter only."
            )
            body = f"{item['question']}\n{lettered(item['options'], parens)}"
            yield _user_turn(tokenizer, f"{body}\n\n{ask}")
            return
        drawn = rng.sample(items, min(7, len(items)))
        shots = [i for i in drawn if i is not item][
            : rng.randint(0, min(5, max(0, len(drawn) - 1)))
        ]
        if self.cot:
            text = rng.choice(
                [
                    "The following are multiple choice questions. Think step by step and then "
                    'finish with "The answer is (X)".\n\n',
                    "Answer each question, explaining your reasoning first.\n\n",
                ]
            )
            for i in shots:
                text += (
                    f"Question: {i['question']}\nOptions:\n{lettered(i['options'], parens)}\n"
                    f"Answer: Let's think step by step. {i['explanation']} The answer is "
                    f"({LETTERS[i['correct']]}).\n\n"
                )
            text += f"Question: {item['question']}\nOptions:\n"
            text += f"{lettered(item['options'], parens)}\nAnswer: Let's think step by step."
        else:
            text = rng.choice(["", "Multiple choice questions with answers.\n\n"])
            for i in shots:
                text += f"{i['question']}\n{lettered(i['options'], parens)}\n"
                text += f"Answer: {LETTERS[i['correct']]}\n\n"
            text += f"{item['question']}\n{lettered(item['options'], parens)}\nAnswer:"
        yield encode(tokenizer, text)


class SyntheticChoiceReasoning(SyntheticChoice):
    name, cot = "s-mc-cot", True


class SyntheticLongQA(SyntheticFormat):
    name, family = "s-longqa", "longqa"

    def render_item(
        self,
        tokenizer: "PreTrainedTokenizerBase",
        item: Item,
        items: list[Item],
        rng: random.Random,
    ) -> Iterator[list[int]]:
        # Distractors answer no item's question, so both pools draw from all of them.
        distractors = synthetic_items()["_distractors"][0]["passages"]
        target = rng.randint(800, MAX_TOKENS - 500)
        chosen = list(item["passages"])
        length = sum(len(encode(tokenizer, p)) for p in chosen)
        while length < target:
            other = rng.choice(distractors)
            chosen.append(other)
            length += len(encode(tokenizer, other)) + 8
        rng.shuffle(chosen)
        label = rng.choice(["Passage", "Document", "Source", "Article"])
        docs = "\n\n".join(f"{label} {i + 1}:\n{p}" for i, p in enumerate(chosen))
        if rng.random() < 0.6:
            ask = rng.choice(
                [
                    "Answer the question using the documents below. Give only the answer.",
                    "Read the following texts, then answer the question briefly.",
                ]
            )
            yield _user_turn(tokenizer, f"{ask}\n\n{docs}\n\nQuestion: {item['question']}")
        else:
            yield encode(tokenizer, f"{docs}\n\nQuestion: {item['question']}\nAnswer:")


class SyntheticConvQA(SyntheticFormat):
    name, family = "s-convqa", "convqa"

    def render_item(
        self,
        tokenizer: "PreTrainedTokenizerBase",
        item: Item,
        items: list[Item],
        rng: random.Random,
    ) -> Iterator[list[int]]:
        q, a = rng.choice([("Q", "A"), ("Question", "Answer"), ("User", "Reader")])
        turns = item["turns"][: rng.randint(2, len(item["turns"]))]
        text = (
            item["passage"] + "\n\n" + "".join(f"{q}: {x}\n\n{a}: {y}\n\n" for x, y in turns[:-1])
        )
        yield encode(tokenizer, f"{text}{q}: {turns[-1][0]}\n\n{a}:")


class SyntheticUserMessage(SyntheticFormat):
    field: str

    def render_item(
        self,
        tokenizer: "PreTrainedTokenizerBase",
        item: Item,
        items: list[Item],
        rng: random.Random,
    ) -> Iterator[list[int]]:
        yield _user_turn(tokenizer, item[self.field])


class SyntheticCode(SyntheticUserMessage):
    name, family, field = "s-code", "code", "task"


class SyntheticRequest(SyntheticUserMessage):
    name, family, field = "s-request", "request", "request"


class OwnText(SyntheticFormat):
    name, family = "self", "self"

    def render_item(
        self,
        tokenizer: "PreTrainedTokenizerBase",
        item: Item,
        items: list[Item],
        rng: random.Random,
    ) -> Iterator[list[int]]:
        ids = encode(tokenizer, item["text"])
        if len(ids) >= 96:
            yield ids[: rng.randint(64, len(ids) - 32)]


SYNTHETIC: list[type[SyntheticFormat]] = [
    SyntheticMath,
    SyntheticChoice,
    SyntheticChoiceReasoning,
    SyntheticLongQA,
    SyntheticConvQA,
    SyntheticCode,
    SyntheticRequest,
    OwnText,
]
