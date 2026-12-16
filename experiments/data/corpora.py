# The corpora that fits, KL training, serving and captures read, by name. Every one is pinned:
# dataset revisions, seeds and templates are part of its identity, and the tests pin its prompts.

import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from kvrelay.corpus import (
    HELD_SHARE,
    Corpus,
    CorpusMixture,
    Messages,
    Pool,
    Streams,
    TokenLengths,
    encode,
    in_pool,
    pool_random,
    render_chat,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


class FineWebEdu:
    name = "fineweb-edu"
    dataset = ("HuggingFaceFW/fineweb-edu", "sample-10BT")
    revision = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
    tokens = 1024
    shuffle_buffer, shuffle_seed = 10_000, 0

    def metadata(self) -> dict[str, str]:
        return {
            "data": f"{'/'.join(self.dataset)}@{self.revision}",
            "tokens": str(self.tokens),
            "shuffle": f"buffer {self.shuffle_buffer}, seed {self.shuffle_seed}",
        }

    def prompts(self, tokenizer: "PreTrainedTokenizerBase") -> Iterator[list[int]]:
        from datasets import load_dataset

        stream = load_dataset(*self.dataset, split="train", revision=self.revision, streaming=True)
        for row in stream.shuffle(seed=self.shuffle_seed, buffer_size=self.shuffle_buffer):
            ids: list[int] = tokenizer(row["text"])["input_ids"]
            if len(ids) >= self.tokens:
                yield ids[: self.tokens]

    def streams(self, tokenizer: "PreTrainedTokenizerBase") -> Streams:
        stream = self.prompts(tokenizer)
        return stream, stream

    def datasets(self) -> dict[str, bool]:
        return {self.dataset[0]: False}


def corpora() -> dict[str, Callable[[], Corpus]]:
    from experiments.data.d3 import d3
    from experiments.data.synthetic import SYNTHETIC

    d2 = [*FORMATS, *SYNTHETIC]
    named: dict[str, Callable[[], Corpus]] = {"fineweb-edu": FineWebEdu}
    for kind in d2:
        named[kind.name] = kind
    named["format-mix"] = lambda: CorpusMixture([kind() for kind in FORMATS], "format-mix")
    named["d2"] = lambda: CorpusMixture([kind() for kind in d2], "d2")
    named["d3"] = d3
    return named


def data_identity(corpus: Corpus) -> dict[str, str]:
    return {f"data.{key}": value for key, value in corpus.metadata().items()}


def corpus(data: str | list[str]) -> Corpus:
    names = [data] if isinstance(data, str) else data
    if not names:
        raise ValueError("data is a corpus name or a list of them, not an empty list")
    named = corpora()
    unknown = [name for name in names if name not in named]
    if unknown:
        raise ValueError(f"unknown corpora {unknown}; choose from {', '.join(named)}")
    parts = [named[name]() for name in names]
    return parts[0] if len(parts) == 1 else CorpusMixture(parts)


MAX_TOKENS = 8192
SQUAD = ("rajpurkar/squad_v2", "3ffb306f725f7d2ce8394bc1873b24868140c412")
SCIQ = ("allenai/sciq", "2c94ad3e1aafab77146f384e23536f97a4849815")
OPENBOOKQA = ("allenai/openbookqa", "388097ea7776314e93a529163e0fea805b8a6454")
COMMONSENSEQA = ("tau/commonsense_qa", "94630fe30dad47192a8546eb75f094926d47e155")
ULTRACHAT = (
    "HuggingFaceH4/ultrachat_200k",
    "8049631c405ae6576f93f445c6b8166f76f5505a",
    "train_sft",
)
NUMINA = ("project-numina/NuminaMath-CoT", "9d8d210c9f6a36c8f3cd84045668c9b7800ef517", "train")
# Hub Parquet conversion of b820378; the original is a single huge JSON array.
OPENHERMES = ("teknium/OpenHermes-2.5", "ec31185efa24f448e5b61c596896becfe9a66873", "train")
# Exclude sources overlapping our benchmarks (GSM8K, MATH via MetaMath, MMLU-Pro via Platypus).
DROPPED = {"gsm8k", "metamath", "platypus"}
LETTERS = "ABCDEFGHIJ"


class PromptFormat:
    name: str
    sources: tuple[tuple[str, ...], ...]
    held_items: str | None

    @property
    def pooled(self) -> bool:
        return self.held_items is not None

    def metadata(self) -> dict[str, str]:
        sources = ", ".join(f"{source[0]}@{source[1]}" for source in self.sources)
        result = {"data": sources, "seed": self.name, "max_tokens": str(MAX_TOKENS)}
        if self.pooled:
            result["version"] = "2"
            result["held_out"] = f"1 in {HELD_SHARE} {self.held_items}, by sha256"
        return result

    def prompts(self, tokenizer: "PreTrainedTokenizerBase") -> Iterator[list[int]]:
        return self._pool(tokenizer, "train")

    def streams(self, tokenizer: "PreTrainedTokenizerBase") -> Streams:
        training = self.prompts(tokenizer)
        if not self.pooled:
            return training, training
        return training, self._pool(tokenizer, "held")

    def datasets(self) -> dict[str, bool]:
        return {source[0]: self.pooled for source in self.sources}

    def _pool(self, tokenizer: "PreTrainedTokenizerBase", pool: Pool) -> Iterator[list[int]]:
        rng = pool_random(self.name, pool)
        return (ids for ids in self.build(tokenizer, rng, pool) if len(ids) <= MAX_TOKENS)

    def build(
        self, tokenizer: "PreTrainedTokenizerBase", rng: random.Random, pool: Pool
    ) -> Iterator[list[int]]:
        raise NotImplementedError


class Math(PromptFormat):
    name = "math"
    sources = (NUMINA,)
    held_items = "problems"

    def build(
        self, tokenizer: "PreTrainedTokenizerBase", rng: random.Random, pool: Pool
    ) -> Iterator[list[int]]:
        examples: list[tuple[str, str]] = []
        for row in _stream(*NUMINA):
            if row["source"] in DROPPED or len(row["problem"]) > 1000:
                continue
            if not in_pool(pool, row["problem"]):
                continue
            worked = _worked(row["solution"])
            if worked is not None and len(row["solution"]) < 700 and len(examples) < 400:
                examples.append((row["problem"], worked))
                continue
            if len(examples) < 8:
                continue
            shots = rng.sample(examples, rng.randint(4, 8))
            text = "".join(f"Q: {q}\nA: {a}\n\n" for q, a in shots)
            yield encode(tokenizer, f"{text}Q: {row['problem']}\nA:")


class MultipleChoice(PromptFormat):
    name = "mc"
    sources = (SCIQ, OPENBOOKQA, COMMONSENSEQA)
    held_items = "questions"
    cot = False

    def build(
        self, tokenizer: "PreTrainedTokenizerBase", rng: random.Random, pool: Pool
    ) -> Iterator[list[int]]:
        questions = _questions(rng, pool)
        by_topic: dict[str, list[MultipleChoiceQuestion]] = defaultdict(list)
        for entry in questions:
            by_topic[entry.topic].append(entry)
        for entry in questions:
            drawn = rng.sample(by_topic[entry.topic], 6)
            shots = [shot for shot in drawn if shot.question != entry.question][:5]
            if self.cot:
                text = (
                    f"Answer these multiple choice questions about {entry.topic}. Reason step by "
                    'step, then end with "The answer is (X)", where X is the letter of the right '
                    "option.\n\n"
                )
                for shot in shots:
                    reason = f" {' '.join(shot.explanation.split())}" if shot.explanation else ""
                    text += (
                        f"Question:\n{shot.question}\nOptions:\n{_options(shot.options)}\nAnswer: "
                        f"Let's think step by step.{reason} The answer is "
                        f"({LETTERS[shot.correct_index]}).\n\n"
                    )
                text += f"Question:\n{entry.question}\nOptions:\n{_options(entry.options)}\n"
                text += "Answer: Let's think step by step."
            else:
                text = f"Multiple choice questions about {entry.topic}, with answers.\n\n"
                for shot in shots:
                    text += (
                        f"{shot.question}\n{_options(shot.options)}\n"
                        f"Answer: {LETTERS[shot.correct_index]}\n\n"
                    )
                text += f"{entry.question}\n{_options(entry.options)}\nAnswer:"
            yield encode(tokenizer, text)


class MultipleChoiceReasoning(MultipleChoice):
    name = "mc-cot"
    cot = True


class Chat(PromptFormat):
    name = "chat"
    sources = (ULTRACHAT, NUMINA, OPENHERMES)
    held_items = "conversations"

    def build(
        self, tokenizer: "PreTrainedTokenizerBase", rng: random.Random, pool: Pool
    ) -> Iterator[list[int]]:
        history: Messages = []
        for messages in _conversations(pool):
            turns = [m for m in messages if m["role"] != "system"]
            users = [i for i, m in enumerate(turns) if m["role"] == "user"]
            if not users:
                continue
            last_user = users[-1]
            ids = render_chat(tokenizer, history + turns[: last_user + 1])
            if len(ids) < 256:
                history += turns
                continue
            history = []
            yield ids


class Passages(PromptFormat):
    name = "passages"
    sources = (SQUAD,)
    held_items = "articles"

    def build(
        self, tokenizer: "PreTrainedTokenizerBase", rng: random.Random, pool: Pool
    ) -> Iterator[list[int]]:
        rows = [row for row in _squad() if in_pool(pool, row["title"])]
        paragraphs = sorted({(row["title"], row["context"]) for row in rows})
        per_article = Counter(title for title, _ in paragraphs)
        length_of = TokenLengths(tokenizer, special_tokens=True)

        for row in rows:
            target = rng.randint(1000, MAX_TOKENS - 500)
            chosen = [(row["title"], row["context"])]
            length = length_of(row["context"])
            others = len(paragraphs) - per_article[row["title"]]
            while length < target:
                # Guard against infinite loop if the pool lacks enough paragraphs.
                if len(chosen) > others:
                    raise SystemExit(f"{self.name} has too few paragraphs to fill a prompt")
                other = rng.choice(paragraphs)
                if other[0] == row["title"] or other in chosen:
                    continue
                chosen.append(other)
                length += length_of(other[1]) + 8
            rng.shuffle(chosen)
            yield passages_prompt(tokenizer, chosen, row["question"])


def passages_prompt(
    tokenizer: "PreTrainedTokenizerBase", chosen: list[tuple[str, str]], question: str
) -> list[int]:
    text = "\n\n".join(
        f"Passage {i + 1}:\n{title.replace('_', ' ')}\n{context}"
        for i, (title, context) in enumerate(chosen)
    )
    content = (
        "Read the passages below and answer the question. Reply with only the answer.\n\n"
        f"{text}\n\nQuestion: {question}"
    )
    return render_chat(tokenizer, [{"role": "user", "content": content}])


class Dialogue(PromptFormat):
    name = "dialogue"
    sources = (SQUAD,)
    held_items = "articles"

    def build(
        self, tokenizer: "PreTrainedTokenizerBase", rng: random.Random, pool: Pool
    ) -> Iterator[list[int]]:
        articles: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in _squad():
            if in_pool(pool, row["title"]):
                articles[row["title"]].append(row)
        titles = sorted(articles)
        while True:
            rng.shuffle(titles)
            for title in titles:
                rows = articles[title]
                contexts = list(dict.fromkeys(row["context"] for row in rows))
                start = 0
                while start < len(contexts):
                    group = contexts[start : start + rng.randint(2, 5)]
                    start += len(group)
                    asked = [row for row in rows if row["context"] in group]
                    if len(asked) < 2:
                        continue
                    rng.shuffle(asked)
                    turns = asked[: rng.randint(2, min(12, len(asked)))]
                    text = "\n\n".join(group) + "\n\n"
                    text += "".join(
                        f"Q: {r['question']}\n\nA: {r['answers']['text'][0]}\n\n"
                        for r in turns[:-1]
                    )
                    yield encode(tokenizer, f"{text}Q: {turns[-1]['question']}\n\nA:")


class Web(PromptFormat):
    name = "web"
    # Shard disjoint from fineweb-edu's early documents (first 20k+).
    SHARD = "sample/10BT/010_00000.parquet"
    sources = ((f"{FineWebEdu.dataset[0]}/{SHARD}", FineWebEdu.revision),)
    held_items = None

    def build(
        self, tokenizer: "PreTrainedTokenizerBase", rng: random.Random, pool: Pool
    ) -> Iterator[list[int]]:
        from datasets import load_dataset

        files = f"hf://datasets/{FineWebEdu.dataset[0]}@{FineWebEdu.revision}/{self.SHARD}"
        rows = load_dataset("parquet", data_files=files, split="train", streaming=True)
        for row in rows.shuffle(seed=0, buffer_size=FineWebEdu.shuffle_buffer):
            ids = encode(tokenizer, row["text"])[: FineWebEdu.tokens]
            if len(ids) >= 256:
                yield ids[: rng.randint(256, len(ids))]


FORMATS: list[type[PromptFormat]] = [
    Math,
    MultipleChoice,
    MultipleChoiceReasoning,
    Chat,
    Passages,
    Dialogue,
    Web,
]


def _stream(name: str, revision: str, split: str) -> Iterator[dict[str, Any]]:
    from datasets import load_dataset

    dataset = load_dataset(name, split=split, revision=revision, streaming=True)
    return iter(cast(Any, dataset.shuffle(seed=0, buffer_size=10_000)))


def _train(name: str, revision: str, config: str | None = None) -> list[dict[str, Any]]:
    from datasets import load_dataset

    rows = load_dataset(name, config, split="train", revision=revision).to_list()
    random.Random(0).shuffle(rows)
    return rows


_BOXED = r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}"


def _worked(solution: str) -> str | None:
    found = re.findall(_BOXED, solution)
    if not found:
        return None
    text = re.sub(rf"\$?{_BOXED}\$?", lambda match: match.group(1), solution)
    return " ".join(text.split()) + f" The answer is {found[-1]}."


class MultipleChoiceQuestion(NamedTuple):
    topic: str
    question: str
    options: list[str]
    correct_index: int
    explanation: str


def _questions(rng: random.Random, pool: Pool) -> list[MultipleChoiceQuestion]:
    questions: list[MultipleChoiceQuestion] = []
    for row in _train(*SCIQ):
        if not in_pool(pool, row["question"]):
            continue
        options = [
            row["correct_answer"],
            row["distractor1"],
            row["distractor2"],
            row["distractor3"],
        ]
        order = rng.sample(range(4), 4)
        options = [options[i] for i in order]
        questions.append(
            MultipleChoiceQuestion(
                "science", row["question"], options, order.index(0), row["support"]
            )
        )
    for spec, config, q_key, topic in (
        (OPENBOOKQA, "main", "question_stem", "science"),
        (COMMONSENSEQA, None, "question", "everyday reasoning"),
    ):
        for row in _train(*spec, config):
            if not in_pool(pool, row[q_key]):
                continue
            labels = row["choices"]["label"]
            questions.append(
                MultipleChoiceQuestion(
                    topic, row[q_key], row["choices"]["text"], labels.index(row["answerKey"]), ""
                )
            )
    rng.shuffle(questions)
    return questions


def _options(options: list[str]) -> str:
    return "\n".join(f"{LETTERS[i]}. {option}" for i, option in enumerate(options))


def _squad() -> list[dict[str, Any]]:
    return [row for row in _train(*SQUAD) if row["answers"]["text"]]


def _conversations(pool: Pool) -> Iterator[Messages]:
    roles = {"system": "system", "human": "user", "gpt": "assistant"}

    def ultrachat() -> Iterator[Messages]:
        for row in _stream(*ULTRACHAT):
            if in_pool(pool, row["prompt"]):
                yield row["messages"]

    def numina() -> Iterator[Messages]:
        for row in _stream(*NUMINA):
            if row["source"] not in DROPPED and in_pool(pool, row["problem"]):
                yield row["messages"]

    def openhermes() -> Iterator[Messages]:
        for row in _stream(*OPENHERMES):
            if row.get("source") in DROPPED:
                continue
            turns = row["conversations"]
            if not all(t["from"] in roles for t in turns):
                continue
            asked = [t["value"] for t in turns if t["from"] == "human"]
            if in_pool(pool, asked[0] if asked else ""):
                yield [{"role": roles[t["from"]], "content": t["value"]} for t in turns]

    sources = [ultrachat(), numina(), openhermes()]
    while sources:
        remaining: list[Iterator[Messages]] = []
        for source in sources:
            item = next(source, None)
            if item is not None:
                yield item
                remaining.append(source)
        sources = remaining
