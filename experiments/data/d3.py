# d3: the corpus that trains mappers for long contexts. A short mix of d2's formats, code,
# reasoning and chat holds 12 of every 16 prompts. Medium (4k to 16k tokens) and long (16k to
# 31.5k) mixes of multi-question QA, long chats, passages, agent trajectories and programmatic
# tracking tasks hold 2 each. Sources that could hold benchmark text drop prompts sharing a
# 13-word run with any benchmark task.

import hashlib
import random
import re
from collections.abc import Callable, Iterator, Sequence
from functools import cache
from typing import TYPE_CHECKING, Any, cast

from experiments.config import ARTIFACTS
from experiments.data.corpora import (
    FORMATS,
    LETTERS,
    FineWebEdu,
    PromptFormat,
    _squad,
    passages_prompt,
)
from experiments.data.synthetic import (
    Item,
    OwnText,
    SyntheticCode,
    SyntheticConvQA,
    SyntheticFormat,
    SyntheticMath,
    SyntheticRequest,
    lettered,
)
from kvrelay.corpus import (
    AFTER_TOKENS,
    HELD_SHARE,
    Corpus,
    CorpusMixture,
    FilteredCorpus,
    Messages,
    Pool,
    PromptText,
    Streams,
    TokenLengths,
    encode,
    in_pool,
    length_bounded,
    pool_random,
    render_chat,
    turn_separators,
)
from kvrelay.files import write_atomically

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

SHORT_MAX = 4_096
MEDIUM_MAX = 16_384
LONG_MAX = 31_500
NGRAM = 13

# QuALITY excluded: quality_mc is a benchmark task.
GITHUB = ("codeparrot/github-code-clean", "c48d40f9e70f0196f8236901ee35807f7d6c44c0")
WILDCHAT = ("allenai/WildChat-1M", "7d6490e462285cf85d91eabea0f9a954fbddcd1f")
OPENTHOUGHTS = ("open-thoughts/OpenThoughts-114k", "bd093c3994fd54d2390985b66988ddf282a55eb6")
LONGALIGN = ("THUDM/LongAlign-10k", "12f17c4baff1001f0d44c4f8feab09ee2ee8c6dc")
SWE = ("nebius/SWE-agent-trajectories", "68195a1450865274106246d0d0296a1d6807b88e")
MUSIQUE = ("dgslibisey/MuSiQue", "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321")
TRIVIA = ("mandarjoshi/trivia_qa", "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f")
DROP = ("ucinlp/drop", "95cda593fae71b60b5b19f82de3fcf3298c1239c")
PROSE_SHARD = "sample/10BT/011_00000.parquet"

type SourceBuilder = Callable[
    ["HubFilesCorpus", "PreTrainedTokenizerBase", random.Random, Pool], Iterator[list[int]]
]
type QAItem = tuple[list[tuple[str, str]], str, str]


def by_prompts(name: str, *weighted: tuple[Corpus, float]) -> CorpusMixture:
    return CorpusMixture([part for part, _ in weighted], name, [share for _, share in weighted])


# Rows of pinned files in a Hugging Face dataset repo, turned into prompts by `build`.
class HubFilesCorpus:
    def __init__(
        self,
        name: str,
        repo: str,
        revision: str,
        files: Sequence[str],
        build: SourceBuilder,
        notes: dict[str, str] | None = None,
    ) -> None:
        self.name = name
        self.repo, self.revision, self.files = repo, revision, list(files)
        self.build = build
        self.notes = notes or {}

    def metadata(self) -> dict[str, str]:
        return {
            "data": f"{self.repo}@{self.revision}: {', '.join(self.files)}",
            "seed": self.name,
            "held_out": f"1 in {HELD_SHARE}, by sha256",
        } | self.notes

    def rows(self, seed: int = 0) -> Iterator[dict[str, Any]]:
        for file in self.files:
            yield from _rows(self.repo, self.revision, file, seed=seed)

    def prompts(self, tokenizer: "PreTrainedTokenizerBase") -> Iterator[list[int]]:
        return self._pool(tokenizer, "train")

    def streams(self, tokenizer: "PreTrainedTokenizerBase") -> Streams:
        return self._pool(tokenizer, "train"), self._pool(tokenizer, "held")

    def datasets(self) -> dict[str, bool]:
        return {self.repo: True}

    def _pool(self, tokenizer: "PreTrainedTokenizerBase", pool: Pool) -> Iterator[list[int]]:
        return self.build(self, tokenizer, pool_random(self.name, pool), pool)


def _rows(repo: str, revision: str, file: str, seed: int = 0) -> Iterator[dict[str, Any]]:
    from datasets import load_dataset

    kind = "json" if file.endswith((".json", ".jsonl")) else "parquet"
    url = f"hf://datasets/{repo}@{revision}/{file}"
    rows = load_dataset(kind, data_files=url, split="train", streaming=True)
    return iter(cast(Any, rows.shuffle(seed=seed, buffer_size=2_000)))


def _ngrams(text: str) -> set[int]:
    words = re.findall(r"\w+", text.lower())
    return {
        int.from_bytes(
            hashlib.blake2b(" ".join(words[i : i + NGRAM]).encode(), digest_size=8).digest(), "big"
        )
        for i in range(len(words) - NGRAM + 1)
    }


def _collect_strings(value: Any, out: list[str]) -> None:
    if isinstance(value, str):
        if len(value) >= 40:
            out.append(value)
    elif isinstance(value, list):
        for item in value:
            _collect_strings(item, out)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_strings(item, out)


_BENCHMARK_NGRAMS: set[int] | None = None


def _benchmark_ngrams() -> set[int]:
    global _BENCHMARK_NGRAMS
    if _BENCHMARK_NGRAMS is not None:
        return _BENCHMARK_NGRAMS
    from experiments.tasks import TASKS
    from kvrelay.evaluation.benchmarks import task_manager

    names = [task.task for task in TASKS]
    tasks_digest = hashlib.sha256(",".join(sorted(names)).encode()).hexdigest()[:12]
    cache_path = ARTIFACTS / "filters" / f"all-tasks-ngram{NGRAM}-{tasks_digest}.bin"
    if cache_path.exists():
        raw = cache_path.read_bytes()
        _BENCHMARK_NGRAMS = {int.from_bytes(raw[i : i + 8], "big") for i in range(0, len(raw), 8)}
        return _BENCHMARK_NGRAMS

    seen: set[int] = set()

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            for child in node.values():
                visit(child)
            return
        for split_fn in ("test_docs", "validation_docs"):
            has_fn = getattr(node, f"has_{split_fn}", None)
            if callable(has_fn) and has_fn():
                for doc in getattr(node, split_fn)():
                    texts: list[str] = []
                    _collect_strings(doc, texts)
                    for text in texts:
                        seen.update(_ngrams(text))

    visit(task_manager().load(names))
    print(f"benchmark filter ({len(names)} tasks): {len(seen)} {NGRAM}-word runs", flush=True)
    try:
        payload = b"".join(v.to_bytes(8, "big") for v in sorted(seen))
        write_atomically(cache_path, lambda tmp: tmp.write_bytes(payload))
    except OSError:
        pass
    _BENCHMARK_NGRAMS = seen
    return seen


def _is_clean(text: str) -> bool:
    return _benchmark_ngrams().isdisjoint(_ngrams(text))


def benchmark_filtered(inner: Corpus) -> FilteredCorpus:
    return FilteredCorpus(
        inner,
        lambda ids, tokenizer: _is_clean(str(tokenizer.decode(ids))),
        {"filter": f"{NGRAM}-word runs of all tasks"},
    )


# d3's own s-math ask and s-mc templates. Its other families read like d2's.
class D3SyntheticMath(SyntheticMath):
    ask = "Solve step by step."


class D3SyntheticChoice(SyntheticFormat):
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
        if rng.random() < 0.35:
            ask = (
                "Think step by step and end with the letter of the right option."
                if self.cot
                else "Reply with only the letter of the right option."
            )
            body = f"{ask}\n\n{item['question']}\n{lettered(item['options'], parens)}"
            yield render_chat(tokenizer, [{"role": "user", "content": body}])
            return
        drawn = rng.sample(items, min(6, len(items)))
        shots = [i for i in drawn if i is not item][: rng.randint(2, min(5, len(drawn) - 1))]
        if self.cot:
            text = (
                "The following are multiple choice questions. Think step by step and then "
                'finish with "The answer is (X)".\n\n'
            )
            for i in shots:
                text += (
                    f"Question: {i['question']}\nOptions:\n{lettered(i['options'], parens)}\n"
                    f"Answer: Let's think step by step. {i['explanation']} "
                    f"The answer is ({LETTERS[i['correct']]}).\n\n"
                )
            text += (
                f"Question: {item['question']}\nOptions:\n{lettered(item['options'], parens)}\n"
                "Answer: Let's think step by step."
            )
        else:
            text = "Multiple choice questions with answers.\n\n"
            for i in shots:
                text += (
                    f"{i['question']}\n{lettered(i['options'], parens)}\n"
                    f"Answer: {LETTERS[i['correct']]}\n\n"
                )
            text += f"{item['question']}\n{lettered(item['options'], parens)}\nAnswer:"
        yield encode(tokenizer, text)


class D3SyntheticChoiceReasoning(D3SyntheticChoice):
    name, cot = "s-mc-cot", True


SYNTH_SHORT: list[type[SyntheticFormat]] = [
    D3SyntheticMath,
    D3SyntheticChoice,
    D3SyntheticChoiceReasoning,
    SyntheticConvQA,
    SyntheticCode,
    SyntheticRequest,
    OwnText,
]


def _build_code(
    source: HubFilesCorpus, tokenizer: "PreTrainedTokenizerBase", rng: random.Random, pool: Pool
) -> Iterator[list[int]]:
    for row in source.rows():
        key = f"{row['repo_name']}/{row['path']}"
        if not in_pool(pool, key):
            continue
        ids = encode(tokenizer, f"File: {key}\n\n{row['code']}")
        if len(ids) >= 256:
            yield ids[: rng.randint(256, min(len(ids), SHORT_MAX))]


def _build_reasoning(
    source: HubFilesCorpus, tokenizer: "PreTrainedTokenizerBase", rng: random.Random, pool: Pool
) -> Iterator[list[int]]:
    for row in source.rows():
        turns = {c["from"]: c["value"] for c in row["conversations"]}
        if "user" not in turns or "assistant" not in turns or len(turns["assistant"]) < 400:
            continue
        if not in_pool(pool, turns["user"]):
            continue
        cut = rng.randint(200, len(turns["assistant"]) - 100)
        messages = [
            {"role": "system", "content": row["system"]},
            {"role": "user", "content": turns["user"]},
            {"role": "assistant", "content": turns["assistant"][:cut]},
        ]
        ids = render_chat(tokenizer, messages, answer_started=True)
        if len(ids) <= SHORT_MAX:
            yield ids


def _wildchat_turns(row: dict[str, Any]) -> Messages | None:
    if row.get("toxic") or row.get("redacted"):
        return None
    turns = [{"role": m["role"], "content": m["content"]} for m in row["conversation"]]
    last = max((i for i, m in enumerate(turns) if m["role"] == "user"), default=-1)
    return turns[: last + 1] if last >= 0 else None


def _build_wildchat(shortest: int, longest: int) -> SourceBuilder:
    def build(
        source: HubFilesCorpus, tokenizer: "PreTrainedTokenizerBase", rng: random.Random, pool: Pool
    ) -> Iterator[list[int]]:
        for row in source.rows():
            turns = _wildchat_turns(row)
            if turns is None or not in_pool(pool, turns[0]["content"]):
                continue
            if shortest > SHORT_MAX and sum(len(t["content"]) for t in turns) < 2 * shortest:
                continue
            ids = render_chat(tokenizer, turns)
            if shortest <= len(ids) <= longest:
                yield ids

    return build


class ChatTurns:
    def __init__(self, tokenizer: "PreTrainedTokenizerBase") -> None:
        self.tokenizer = tokenizer
        self.between_ans_and_user, self.close_user = turn_separators(tokenizer)

    def prompt(self, content: str) -> list[int]:
        return render_chat(self.tokenizer, [{"role": "user", "content": content}])

    def pack_answers(
        self, first_answer: str, followups: Sequence[tuple[str, str]]
    ) -> tuple[list[int], list[bool]]:
        ans = self.tokenizer.encode(first_answer, add_special_tokens=False)
        after, scored = list(ans), [True] * len(ans)
        for question, answer in followups:
            q_ids = self.tokenizer.encode(question, add_special_tokens=False)
            a_ids = self.tokenizer.encode(answer, add_special_tokens=False)
            chunk = self.between_ans_and_user + q_ids + self.close_user + a_ids
            if len(after) + len(chunk) > AFTER_TOKENS:
                break
            after += chunk
            scored += [False] * (len(chunk) - len(a_ids)) + [True] * len(a_ids)
        return after, scored


_QA_INSTRUCTIONS = (
    "Read the passages below and answer the question concisely. Reply with only the answer.",
    "Answer the question based on the given passages. Give only the answer.",
)


def _pack_multi_qa(
    items: list[QAItem],
    tokenizer: "PreTrainedTokenizerBase",
    rng: random.Random,
    shortest: int,
    longest: int,
) -> Iterator[list[int]]:
    if len(items) < 6:
        return
    turns = ChatTurns(tokenizer)
    tok_len = TokenLengths(tokenizer, special_tokens=False)

    idx, order = 0, list(range(len(items)))
    while True:
        rng.shuffle(order)
        for start in order:
            target = rng.randint(shortest, longest - 400)
            chosen_items = [items[start]]
            passages = list(items[start][0])
            seen_texts = {body for _, body in passages}
            total = sum(tok_len(body) + 12 for _, body in passages)
            extra_qa, tries = rng.randint(3, 7), 0
            while total < target and tries < 200:
                tries += 1
                cand = items[rng.randrange(len(items))]
                new_p = [(t, b) for t, b in cand[0] if b not in seen_texts]
                if not new_p:
                    continue
                added = sum(tok_len(b) + 12 for _, b in new_p)
                if total + added > longest - 250:
                    continue
                for t, b in new_p:
                    passages.append((t, b))
                    seen_texts.add(b)
                total += added
                if len(chosen_items) < 1 + extra_qa:
                    chosen_items.append(cand)
            if total < shortest - 200:
                continue
            rng.shuffle(passages)
            rng.shuffle(chosen_items)
            body = "\n\n".join(
                f"Passage {i + 1}:\n{title}\n{text}" if title else f"Passage {i + 1}:\n{text}"
                for i, (title, text) in enumerate(passages)
            )
            ask = _QA_INSTRUCTIONS[idx % len(_QA_INSTRUCTIONS)]
            idx += 1
            first_q, first_a = chosen_items[0][1], chosen_items[0][2]
            prompt = turns.prompt(f"{ask}\n\n{body}\n\nQuestion: {first_q}")
            if not (shortest <= len(prompt) <= longest):
                continue
            after, scored = turns.pack_answers(
                first_a, [(f"Question: {q}", a) for _, q, a in chosen_items[1:]]
            )
            if after and any(scored):
                yield PromptText(prompt, after, scored)


@cache
def _musique_items(pool: Pool) -> list[QAItem]:
    items: list[QAItem] = []
    for row in _rows(*MUSIQUE, "musique_ans_v1.0_train.jsonl"):
        if not row.get("answerable", True) or not in_pool(pool, str(row["id"])):
            continue
        kept = [
            (p["title"], p["paragraph_text"])
            for p in row["paragraphs"]
            if p.get("is_supporting") and _is_clean(p["paragraph_text"])
        ]
        if kept and row.get("answer"):
            items.append((kept, row["question"], str(row["answer"])))
    return items


@cache
def _trivia_items(pool: Pool) -> list[QAItem]:
    cap = 2_500 if pool == "train" else 400
    items: list[QAItem] = []
    for i in range(7):
        for row in _rows(*TRIVIA, f"rc.wikipedia/train-{i:05d}-of-00007.parquet"):
            if not in_pool(pool, row["question"]):
                continue
            pages = row["entity_pages"]
            kept = [
                (t, b[:8000])
                for t, b in zip(pages["title"], pages["wiki_context"], strict=True)
                if b and _is_clean(b[:8000])
            ]
            ans = row["answer"]["value"]
            if kept and ans:
                items.append((kept[:2], row["question"], str(ans)))
            if len(items) >= cap:
                return items
    return items


@cache
def _drop_items(pool: Pool) -> list[QAItem]:
    items: list[QAItem] = []
    for row in _rows(*DROP, "data/train-00000-of-00001.parquet"):
        passage = row["passage"]
        if not in_pool(pool, passage) or not _is_clean(passage):
            continue
        if spans := row["answers_spans"]["spans"]:
            items.append(([("", passage)], row["question"], ", ".join(spans)))
    return items


def _build_qa(loader: Callable[[Pool], list[QAItem]], shortest: int, longest: int) -> SourceBuilder:
    def build(
        source: HubFilesCorpus, tokenizer: "PreTrainedTokenizerBase", rng: random.Random, pool: Pool
    ) -> Iterator[list[int]]:
        del source
        yield from _pack_multi_qa(loader(pool), tokenizer, rng, shortest, longest)

    return build


def _build_long_align(shortest: int, longest: int) -> SourceBuilder:
    def build(
        source: HubFilesCorpus, tokenizer: "PreTrainedTokenizerBase", rng: random.Random, pool: Pool
    ) -> Iterator[list[int]]:
        del rng
        for row in source.rows():
            turns = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
            last_user = max((i for i, m in enumerate(turns) if m["role"] == "user"), default=-1)
            if last_user < 0:
                continue
            kept = turns[: last_user + 1]
            if sum(len(m["content"]) for m in kept) < 2 * shortest or not in_pool(
                pool, kept[0]["content"][:512]
            ):
                continue
            ids = render_chat(tokenizer, kept)
            if shortest <= len(ids) <= longest:
                yield ids

    return build


def _build_swe(shortest: int, longest: int) -> SourceBuilder:
    roles = {"user": "user", "ai": "assistant"}

    def build(
        source: HubFilesCorpus, tokenizer: "PreTrainedTokenizerBase", rng: random.Random, pool: Pool
    ) -> Iterator[list[int]]:
        for row in source.rows():
            turns: Messages = []
            for m in row["trajectory"]:
                if m["role"] == "system":
                    turns.append({"role": "system", "content": m["system_prompt"] or ""})
                elif m["role"] in roles and m["text"]:
                    turns.append({"role": roles[m["role"]], "content": m["text"]})
            if len(turns) < 3 or not in_pool(pool, turns[1]["content"][:512]):
                continue
            target = rng.randint(shortest, longest)
            chars, end = 0, 0
            for i, turn in enumerate(turns):
                chars += len(turn["content"])
                if turn["role"] == "assistant" and chars > 3 * target:
                    end = i
                    break
            if end == 0:
                continue
            ids = render_chat(tokenizer, turns[:end])
            if shortest <= len(ids) <= longest:
                yield ids

    return build


@cache
def _clean_squad(pool: Pool) -> list[dict[str, Any]]:
    return [row for row in _squad() if in_pool(pool, row["title"]) and _is_clean(row["context"])]


# Like d2's passages, cut to a length range, cleaned of benchmark text, and cycling forever.
class LongPassages(PromptFormat):
    sources = (("rajpurkar/squad_v2", "3ffb306f725f7d2ce8394bc1873b24868140c412"),)
    held_items = "articles"

    def __init__(self, shortest: int, longest: int, name: str) -> None:
        self.shortest, self.longest, self.name = shortest, longest, name

    def metadata(self) -> dict[str, str]:
        return super().metadata() | {
            "length_bounds": f"{self.shortest}..{self.longest}",
            "filter": f"{NGRAM}-word runs of all tasks",
        }

    def _pool(self, tokenizer: "PreTrainedTokenizerBase", pool: Pool) -> Iterator[list[int]]:
        return (
            ids
            for ids in self.build(tokenizer, pool_random(self.name, pool), pool)
            if self.shortest <= len(ids) <= self.longest
        )

    def build(
        self, tokenizer: "PreTrainedTokenizerBase", rng: random.Random, pool: Pool
    ) -> Iterator[list[int]]:
        rows = list(_clean_squad(pool))
        paragraphs = sorted({(row["title"], row["context"]) for row in rows})
        tok_len = TokenLengths(tokenizer, special_tokens=True)
        while True:
            rng.shuffle(rows)
            for row in rows:
                target = rng.randint(self.shortest, self.longest - 400)
                chosen, seen = [(row["title"], row["context"])], {row["context"]}
                length, tries = tok_len(row["context"]), 0
                while length < target and tries < 500:
                    tries += 1
                    other = rng.choice(paragraphs)
                    if other[0] == row["title"] or other[1] in seen:
                        continue
                    chosen.append(other)
                    seen.add(other[1])
                    length += tok_len(other[1]) + 10
                rng.shuffle(chosen)
                yield passages_prompt(tokenizer, chosen, row["question"])


_TEAMS = ("Atlas", "Boreal", "Cobalt", "Delta", "Ember", "Fjord", "Garnet", "Helios", "Ion", "Jade")
_SITES = ("Oslo", "Kyoto", "Lima", "Bern", "Riga", "Perth", "Ghent", "Tunis", "Baku", "Cork")
_NAMES = ("Nora", "Tariq", "Mina", "Soren", "Priya", "Devon", "Keiko", "Mateo", "Hana", "Idris")


def _prose_paragraphs(pool: Pool) -> Iterator[str]:
    from datasets import load_dataset

    files = f"hf://datasets/{FineWebEdu.dataset[0]}@{FineWebEdu.revision}/{PROSE_SHARD}"
    rows = load_dataset("parquet", data_files=files, split="train", streaming=True)
    for row in rows.shuffle(seed=7, buffer_size=4_000):
        text = str(row["text"]).strip()
        if len(text) < 400 or not in_pool(pool, text[:256]):
            continue
        for para in text.split("\n\n"):
            para = para.strip()
            if 200 <= len(para) <= 1500:
                yield para


# Long prose with embedded logs to track or parameter chains to compute, asked about at the end.
class ProseWithEmbeddedTasks:
    def __init__(self, shortest: int, longest: int, name: str) -> None:
        self.shortest, self.longest, self.name = shortest, longest, name

    def metadata(self) -> dict[str, str]:
        return {
            "data": f"{FineWebEdu.dataset[0]}/{PROSE_SHARD}@{FineWebEdu.revision}",
            "kind": "long-track+long-math",
            "length_bounds": f"{self.shortest}..{self.longest}",
            "held_out": f"1 in {HELD_SHARE}, by sha256",
        }

    def datasets(self) -> dict[str, bool]:
        return {f"{FineWebEdu.dataset[0]}/{PROSE_SHARD}": True}

    def prompts(self, tokenizer: "PreTrainedTokenizerBase") -> Iterator[list[int]]:
        return self._stream(tokenizer, "train")

    def streams(self, tokenizer: "PreTrainedTokenizerBase") -> Streams:
        return self._stream(tokenizer, "train"), self._stream(tokenizer, "held")

    # Seeded by pool name, unlike pool_random, because the stored prompts were made that way.
    def _stream(self, tokenizer: "PreTrainedTokenizerBase", pool: Pool) -> Iterator[list[int]]:
        rng, turns, prose, step = (
            random.Random(f"{self.name}-{pool}-0"),
            ChatTurns(tokenizer),
            _prose_paragraphs(pool),
            0,
        )
        while True:
            target = rng.randint(self.shortest, self.longest - 400)
            chunks: list[str] = []
            tok_count = 0
            while tok_count < target:
                para = next(prose, None)
                if para is None:
                    prose = _prose_paragraphs(pool)
                    para = next(prose)
                chunks.append(para)
                tok_count += len(tokenizer.encode(para, add_special_tokens=False)) + 2
            if step % 2 == 0:
                notes, qas = _tracking_task(rng)
                header = (
                    "The document below contains embedded operational logs. "
                    "Answer each question using the final state in the logs. "
                    "Reply with only the answer."
                )
            else:
                notes, qas = _arithmetic_chain_task(rng)
                header = (
                    "The document below contains embedded parameter definitions. "
                    "Compute the exact integer value requested. Reply with only the number."
                )
            step += 1
            positions = sorted(rng.sample(range(len(chunks) + 1), min(len(notes), len(chunks))))
            merged: list[str] = []
            note_idx = 0
            for pos, chunk in enumerate(chunks):
                while note_idx < len(positions) and positions[note_idx] == pos:
                    merged.append(notes[note_idx])
                    note_idx += 1
                merged.append(chunk)
            merged.extend(notes[note_idx:])
            prompt = turns.prompt(f"{header}\n\n{'\n\n'.join(merged)}\n\nQuestion: {qas[0][0]}")
            if not (self.shortest <= len(prompt) <= self.longest):
                continue
            after, scored = turns.pack_answers(
                qas[0][1], [(f"Question: {q}", a) for q, a in qas[1:]]
            )
            if after and any(scored):
                yield PromptText(prompt, after, scored)


def _tracking_task(rng: random.Random) -> tuple[list[str], list[tuple[str, str]]]:
    people, teams, sites = rng.sample(_NAMES, 6), rng.sample(_TEAMS, 6), rng.sample(_SITES, 6)
    team_of = dict(zip(people, teams, strict=True))
    site_of = dict(zip(teams, sites, strict=True))
    codes = {t: f"{rng.randint(100, 999)}-{chr(rng.randint(65, 90))}" for t in teams}
    notes = [
        f"[LOG] {p} was assigned to project {team_of[p]} (code {codes[team_of[p]]})."
        for p in people
    ]
    notes += [f"[LOG] Project {t} is headquartered in {site_of[t]}." for t in teams]
    for p in rng.sample(people, 3):
        team_of[p] = rng.choice([t for t in teams if t != team_of[p]])
        notes.append(f"[LOG] Update: {p} transferred to project {team_of[p]}.")
    for t in rng.sample(teams, 2):
        site_of[t] = rng.choice([s for s in _SITES if s != site_of[t]])
        notes.append(f"[LOG] Update: Project {t} relocated to {site_of[t]}.")
    qas = [
        (f"Which city is {p}'s current project located in?", site_of[team_of[p]])
        if rng.random() < 0.5
        else (f"What is the project code for {p}'s current project?", codes[team_of[p]])
        for p in rng.sample(people, 5)
    ]
    return notes, qas


def _arithmetic_chain_task(rng: random.Random) -> tuple[list[str], list[tuple[str, str]]]:
    tags = [f"reg_{chr(97 + i)}{rng.randint(1, 9)}" for i in range(10)]
    vals: dict[str, int] = {}
    notes: list[str] = []
    for i, tag in enumerate(tags):
        if i < 3:
            vals[tag] = rng.randint(5, 45)
            notes.append(f"[PARAM] Set {tag} = {vals[tag]}.")
            continue
        src, op = tags[rng.randrange(i)], rng.choice(("+", "-", "*"))
        if op == "+":
            k = rng.randint(3, 30)
            vals[tag] = vals[src] + k
        elif op == "-":
            k = rng.randint(2, 20)
            vals[tag] = vals[src] - k
        else:
            k = rng.randint(2, 4)
            vals[tag] = vals[src] * k
        notes.append(f"[PARAM] Define {tag} = {src} {op} {k}.")
    qas = [(f"What is the value of {tag}?", str(vals[tag])) for tag in rng.sample(tags[3:], 5)]
    return notes, qas


def _wildchat_files(first: int, count: int) -> list[str]:
    return [f"data/train-{i:05d}-of-00014.parquet" for i in range(first, first + count)]


def d3() -> Corpus:
    d2_short = by_prompts(
        "d2-short",
        *(
            (length_bounded(k(), 32, SHORT_MAX, "-short"), 1.0)
            for k in FORMATS
            if k.name != "passages"
        ),
        *((length_bounded(k(repeat=True), 32, SHORT_MAX, "-short"), 1.0) for k in SYNTH_SHORT),
    )
    short = by_prompts(
        "d3-short",
        (d2_short, 0.50),
        (
            HubFilesCorpus(
                "code-short",
                *GITHUB,
                [f"data/train-{i:05d}-of-00880.parquet" for i in (11, 12)],
                _build_code,
            ),
            0.20,
        ),
        (
            benchmark_filtered(
                HubFilesCorpus(
                    "reasoning-short",
                    *OPENTHOUGHTS,
                    [f"data/train-{i:05d}-of-00006.parquet" for i in range(6)],
                    _build_reasoning,
                )
            ),
            0.15,
        ),
        (
            benchmark_filtered(
                HubFilesCorpus(
                    "wildchat-short",
                    *WILDCHAT,
                    _wildchat_files(0, 2),
                    _build_wildchat(64, SHORT_MAX),
                )
            ),
            0.15,
        ),
    )

    def long_bucket(label: str, lo: int, hi: int) -> Corpus:
        qa = by_prompts(
            f"qa-{label}",
            (
                HubFilesCorpus(
                    f"musique-{label}",
                    *MUSIQUE,
                    ["musique_ans_v1.0_train.jsonl"],
                    _build_qa(_musique_items, lo, hi),
                    {"scored": "answers"},
                ),
                0.45,
            ),
            (
                HubFilesCorpus(
                    f"trivia-{label}",
                    *TRIVIA,
                    [f"rc.wikipedia/train-{i:05d}-of-00007.parquet" for i in range(7)],
                    _build_qa(_trivia_items, lo, hi),
                    {"scored": "answers"},
                ),
                0.35,
            ),
            (
                HubFilesCorpus(
                    f"drop-{label}",
                    *DROP,
                    ["data/train-00000-of-00001.parquet"],
                    _build_qa(_drop_items, lo, hi),
                    {"scored": "answers"},
                ),
                0.20,
            ),
        )
        return by_prompts(
            f"d3-{label}",
            (qa, 0.40),
            (
                benchmark_filtered(
                    HubFilesCorpus(
                        f"long-align-{label}",
                        *LONGALIGN,
                        ["long.jsonl"],
                        _build_long_align(lo, hi),
                    )
                ),
                0.15,
            ),
            (LongPassages(lo, hi, f"passages-{label}"), 0.15),
            (
                HubFilesCorpus(
                    f"swe-{label}",
                    *SWE,
                    [f"data/train-{i:05d}-of-00012.parquet" for i in range(12)],
                    _build_swe(lo, hi),
                ),
                0.15,
            ),
            (ProseWithEmbeddedTasks(lo, hi, f"prog-{label}"), 0.15),
        )

    return by_prompts(
        "d3",
        (short, 12.0),
        (long_bucket("medium", SHORT_MAX + 1, MEDIUM_MAX), 2.0),
        (long_bucket("long", MEDIUM_MAX + 1, LONG_MAX), 2.0),
    )
