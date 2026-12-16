import hashlib
import re
from collections.abc import Generator, Iterator
from itertools import islice
from typing import Any, cast

import pytest
from transformers import AutoTokenizer

from experiments.data import corpora, synthetic
from experiments.data.corpora import (  # pyright: ignore[reportPrivateUsage]
    _worked,
    corpus,
)
from kvrelay.corpus import (
    Corpus,
    CorpusMixture,
    PromptText,
    holding,
    packed,
    render_chat,
    shared_streams,
    take_splits,
)
from kvrelay.text import ModelText, chat_text

NO_TOKENIZER = cast(Any, None)


class FakeCorpus:
    def __init__(self, name: str, start: int, count: int, length: int = 1) -> None:
        self.name, self.start, self.count, self.length = name, start, count, length

    def metadata(self) -> dict[str, str]:
        return {"start": str(self.start)}

    def prompts(self, tokenizer: Any) -> Iterator[list[int]]:
        for i in range(self.start, self.start + self.count):
            yield [i] * self.length

    def streams(self, tokenizer: Any) -> tuple[Iterator[list[int]], Iterator[list[int]]]:
        stream = self.prompts(tokenizer)
        return stream, stream

    def datasets(self) -> dict[str, bool]:
        return {self.name: False}


class PooledFakeCorpus(FakeCorpus):
    def __init__(self, name: str, start: int, count: int, held: int) -> None:
        super().__init__(name, start, count)
        self.held = held

    def streams(self, tokenizer: Any) -> tuple[Iterator[list[int]], Iterator[list[int]]]:
        return self.prompts(tokenizer), FakeCorpus(self.name, self.held, self.count).prompts(None)

    def datasets(self) -> dict[str, bool]:
        return {self.name: True}


def test_mixtures_balance_tokens() -> None:
    mix = CorpusMixture([FakeCorpus("a", 0, 3), FakeCorpus("b", 10, 2)])
    assert mix.name == "a+b"
    assert mix.metadata() == {"shares": "equal tokens", "a.start": "0", "b.start": "10"}
    assert list(mix.prompts(NO_TOKENIZER)) == [[0], [10], [1], [11], [2]]
    long = CorpusMixture(
        [FakeCorpus("short", 0, 20), FakeCorpus("long", 100, 3, length=4)], "named"
    )
    assert long.name == "named"
    lengths = [len(ids) for ids in long.prompts(NO_TOKENIZER)]
    assert lengths[:10] == [1, 4, 1, 1, 1, 1, 4, 1, 1, 1]


def test_splits_by_tokens_then_held_out() -> None:
    long = FakeCorpus("l", 0, 10, length=3)
    [(train, held)] = take_splits(long, NO_TOKENIZER, [(7, 2)])
    assert train == [[0] * 3, [1] * 3, [2] * 3]
    assert held == [[3] * 3, [4] * 3]
    with pytest.raises(SystemExit, match="before 100 training tokens"):
        take_splits(long, NO_TOKENIZER, [(100, 1)])
    with pytest.raises(SystemExit, match="before 9 held-out"):
        take_splits(long, NO_TOKENIZER, [(6, 9)])


def test_splits_follow_each_other() -> None:
    long = FakeCorpus("l", 0, 12, length=3)
    first, second = take_splits(long, NO_TOKENIZER, [(6, 1), (4, 2)])
    assert first == ([[0] * 3, [1] * 3], [[2] * 3])
    assert second == ([[3] * 3, [4] * 3], [[5] * 3, [6] * 3])


def test_splits_stop_at_their_budget() -> None:
    def endless() -> Iterator[list[int]]:
        i = 0
        while True:
            yield [i]
            i += 1

    class EndlessFakeCorpus(FakeCorpus):
        def prompts(self, tokenizer: Any) -> Iterator[list[int]]:
            return endless()

    [(train, held)] = take_splits(EndlessFakeCorpus("e", 0, 0), NO_TOKENIZER, [(2, 0)])
    assert (train, held) == ([[0], [1]], [])
    stream = endless()
    assert holding(stream, 0) == []
    assert next(stream) == [0]


def test_packing_ends_with_its_prompts() -> None:
    prompts = iter([[1, 2], [3], [4, 5, 6], [7]])
    assert list(packed(prompts, 3)) == [[1, 2, 3], [4, 5, 6]]


def test_names_corpora_from_configs() -> None:
    assert corpus("fineweb-edu").name == "fineweb-edu"
    assert corpus(["math", "chat"]).name == "math+chat"
    assert corpus("format-mix").name == "format-mix"
    assert "mc-cot.seed" in corpus("format-mix").metadata()


# Llama's chat template already emits BOS; avoid duplicating it.
def test_chat_prompts_open_like_benchmarks() -> None:
    revision = "4699cc75b550f9c6f3173fb80f4703b62d946aa5"
    tokenizer = AutoTokenizer.from_pretrained("unsloth/Llama-3.1-8B-Instruct", revision=revision)
    messages = [{"role": "user", "content": "What is 2 + 2?"}]
    ids = render_chat(tokenizer, messages)
    assert ids == ModelText(tokenizer, [0]).prompt(chat_text(messages))
    assert ids[0] == tokenizer.bos_token_id
    assert ids.count(tokenizer.bos_token_id) == 1


def test_pooled_splits_take_held_out_prompts_apart() -> None:
    first, second = take_splits(
        PooledFakeCorpus("p", 0, 10, held=100), NO_TOKENIZER, [(2, 1), (2, 2)]
    )
    assert first == ([[0], [1]], [[100]])
    assert second == ([[2], [3]], [[101], [102]])


def test_mixtures_of_pooled_and_single_streams() -> None:
    mix = CorpusMixture([PooledFakeCorpus("p", 0, 10, held=100), FakeCorpus("n", 50, 10)])
    assert mix.datasets() == {"p": True, "n": False}
    [(train, held)] = take_splits(mix, NO_TOKENIZER, [(4, 2)])
    assert train == [[0], [50], [1], [51]]
    assert held == [[100], [52]]
    assert shared_streams(mix, PooledFakeCorpus("p", 0, 1, held=0)) == set()
    assert shared_streams(mix, FakeCorpus("p", 0, 1)) == {"p"}
    assert shared_streams(mix, FakeCorpus("n", 0, 1)) == {"n"}


def test_worked_answers_keep_each_boxed_answer() -> None:
    solution = "First $\\boxed{2}$, then \\boxed{x^{2}}."
    assert _worked(solution) == "First 2, then x^{2}. The answer is x^{2}."
    assert _worked("no answer here") is None


def test_pooled_formats_record_their_held_out_rule() -> None:
    meta = corpus("format-mix").metadata()
    for name in ("math", "mc", "mc-cot", "chat", "passages", "dialogue"):
        assert meta[f"{name}.version"] == "2"
        assert meta[f"{name}.held_out"].startswith("1 in 16 ")
    assert "web.version" not in meta
    assert "web.held_out" not in meta


_TAG = re.compile(r"<([a-z]+\d+)>")


class _Tokenizer:
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [ord(c) for c in text]

    def apply_chat_template(self, messages: list[dict[str, str]], **_: object) -> str:
        return "".join(f"[{m['role']}]{m['content']}" for m in messages) + "[assistant]"


FAKE_TOKENIZER = cast(Any, _Tokenizer())


def _text(ids: list[int]) -> str:
    return "".join(chr(i) for i in ids)


def _tags(ids: list[int]) -> set[str]:
    return set(_TAG.findall(_text(ids)))


def _choices(prefix: str, n: int) -> dict[str, list[str]]:
    return {"label": ["A", "B", "C", "D"], "text": [f"{prefix} option {i}" for i in range(n)]}


def _fake_train(name: str, revision: str, config: str | None = None) -> list[dict[str, Any]]:
    if name == corpora.SCIQ[0]:
        return [
            {
                "question": f"<q{i}> Which particle has charge {i}?",
                "correct_answer": f"right {i}",
                "distractor1": f"wrong {i}a",
                "distractor2": f"wrong {i}b",
                "distractor3": f"wrong {i}c",
                "support": f"Support for {i}.",
            }
            for i in range(300)
        ]
    if name == corpora.OPENBOOKQA[0]:
        return [
            {
                "question_stem": f"<o{i}> Stem {i}?",
                "choices": _choices(f"o{i}", 4),
                "answerKey": "B",
            }
            for i in range(100)
        ]
    if name == corpora.COMMONSENSEQA[0]:
        return [
            {"question": f"<c{i}> Where is {i}?", "choices": _choices(f"c{i}", 4), "answerKey": "C"}
            for i in range(300)
        ]
    if name == corpora.SQUAD[0]:
        rows: list[dict[str, Any]] = []
        for article in range(200):
            for paragraph in range(5):
                context = f"<p{article * 10 + paragraph}> " + "word " * 80
                for question in range(3):
                    answers = [] if question == 2 else [f"answer {question}"]
                    rows.append(
                        {
                            "title": f"<t{article}>_Title",
                            "context": context,
                            "question": f"Question {question} on {article}.{paragraph}?",
                            "answers": {"text": answers},
                        }
                    )
        return rows
    raise AssertionError(f"no fake for {name}")


def _fake_stream(name: str, revision: str, split: str) -> Iterator[dict[str, Any]]:
    if name == corpora.NUMINA[0]:
        for i in range(20_000):
            problem = f"<m{i}> What is {i} + 1?"
            padding = "x " * 400 if i % 3 == 0 else ""
            solution = f"{padding}So $\\boxed{{{i}}}$ and then $\\boxed{{{i + 1}}}$."
            yield {
                "source": "gsm8k" if i % 50 == 0 else "orca_math",
                "problem": problem,
                "solution": solution,
                "messages": [
                    {"role": "user", "content": problem},
                    {"role": "assistant", "content": solution},
                ],
            }
    elif name == corpora.ULTRACHAT[0]:
        for i in range(20_000):
            prompt = f"<u{i}> Tell me about {i}."
            yield {
                "prompt": prompt,
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "Sure. " * 30},
                ],
            }
    elif name == corpora.OPENHERMES[0]:
        for i in range(20_000):
            yield {
                "source": None,
                "conversations": [
                    {"from": "human", "value": f"<h{i}> Explain {i}."},
                    {"from": "gpt", "value": "Because. " * 30},
                ],
            }
    else:
        raise AssertionError(f"no fake for {name}")


@pytest.fixture
def fake_data(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(corpora, "_train", _fake_train)
    monkeypatch.setattr(corpora, "_stream", _fake_stream)


def _pool_tags(data: str | list[str], count: int) -> tuple[set[str], set[str]]:
    train, held = corpus(data).streams(FAKE_TOKENIZER)
    seen: list[set[str]] = []
    for stream in (train, held):
        found: set[str] = set()
        for ids in islice(stream, count):
            found |= _tags(ids)
        seen.append(found)
    return seen[0], seen[1]


@pytest.mark.usefixtures("fake_data")
@pytest.mark.parametrize(
    "data", [["mc", "mc-cot"], ["passages", "dialogue"], ["math", "chat"], "format-mix"]
)
def test_pooled_formats_hold_items_apart_across_formats(data: str | list[str]) -> None:
    if data == "format-mix":
        data = [kind.name for kind in corpora.FORMATS if kind.name != "web"]
    train, held = _pool_tags(data, 120)
    assert train
    assert held
    assert not train & held


def _fake_items() -> dict[str, list[dict[str, Any]]]:
    n = range(400)
    options = ["red", "green", "blue", "gray"]
    turns = [["Who?", "Ann."], ["Where?", "Here."], ["When?", "Now."]]
    return {
        "math": [
            {"problem": f"<sm{i}> What is {i} + 1?", "solution": "Add one.", "answer": f"{i + 1}"}
            for i in n
        ],
        "mc": [
            {"question": f"<sq{i}> Pick?", "options": options, "correct": 1, "explanation": "So."}
            for i in n
        ],
        "longqa": [{"passages": [f"<sl{i}> Fact {i}."], "question": "Which?"} for i in n],
        "_distractors": [{"passages": [f"Filler {i}. " * 40 for i in range(50)]}],
        "convqa": [{"passage": f"<sc{i}> A story.", "turns": turns} for i in n],
        "code": [{"task": f"<sk{i}> Write a sort."} for i in n],
        "request": [{"request": f"<sr{i}> Plan a trip."} for i in n],
        "self": [{"text": f"<ss{i}> " + "words " * 40} for i in n],
    }


@pytest.mark.parametrize("d3", [False, True])
def test_synthetic_families_hold_items_apart(monkeypatch: pytest.MonkeyPatch, d3: bool) -> None:
    from experiments.data.d3 import SYNTH_SHORT

    monkeypatch.setattr(synthetic, "synthetic_items", _fake_items)
    kinds = SYNTH_SHORT if d3 else synthetic.SYNTHETIC
    mixed = CorpusMixture([kind() for kind in kinds])
    train, held = mixed.streams(FAKE_TOKENIZER)
    seen: list[set[str]] = []
    for stream in (train, held):
        found: set[str] = set()
        for ids in islice(stream, 200):
            found |= _tags(ids)
        seen.append(found)
    assert {tag[:2] for tag in seen[0]} == {tag[:2] for tag in seen[1]}
    assert not seen[0] & seen[1]


@pytest.mark.usefixtures("fake_data")
def test_passages_never_repeat_a_paragraph() -> None:
    count = 0
    for ids in islice(corpus("passages").prompts(FAKE_TOKENIZER), 60):
        paragraphs = re.findall(r"<p\d+>", _text(ids))
        count += len(paragraphs) - len(set(paragraphs))
    assert count == 0


# Pinned digests catch prompt-builder changes that require bumping the format version.
PROMPT_DIGESTS = {
    "math": ("85bf0838078c3529", "8eb1b46b5fbdd2d6"),
    "mc": ("9a3ddcb46a2aff89", "c36c0bcdde9b44da"),
    "mc-cot": ("44c633b69b0a0a0b", "f07d5038ffb80fb6"),
    "chat": ("3d97bdcf6a0dc264", "21883db336984ee7"),
    "passages": ("3aed9b31693d7d09", "a29687ed081088c9"),
    "dialogue": ("694b00dd7f607d3a", "244ab344d5b3bd1b"),
}


@pytest.mark.usefixtures("fake_data")
def test_pooled_formats_pin_their_prompts() -> None:
    got: dict[str, tuple[str, str]] = {}
    for kind in corpora.FORMATS:
        if kind.name == "web":
            continue
        train, held = kind().streams(FAKE_TOKENIZER)
        got[kind.name] = (_digest(train, 20), _digest(held, 20))
    assert got == PROMPT_DIGESTS


# Saved fits and captures trained on these prompts. Each part of a mixture is pinned under its
# mixture's path, so parts with small weights are covered too. None marks a corpus that can't
# build yet. Copied from a --run-data run. Recopy only when a prompt change is intended.
REAL_PROMPT_DIGESTS: dict[str, tuple[str, str]] = {
    "chat": ("887c49e564ef98b0", "c82a74d54d589026"),
    "d2": ("716ba8f18a4cfec2", "ac46f2f71cbb48c3"),
    "d2/chat": ("887c49e564ef98b0", "c82a74d54d589026"),
    "d2/dialogue": ("d0c315bcd38bd221", "2e756dbf9531f9a4"),
    "d2/math": ("cf67d527992701f1", "cf921d4cc489b7b7"),
    "d2/mc": ("c674d9637c0fcc4d", "faeae027abe79177"),
    "d2/mc-cot": ("1a3ac4c26c603080", "a25dce04e379db41"),
    "d2/passages": ("e6d37f35efaeb455", "19963519b8780e13"),
    "d2/s-code": ("274ffe6325e33954", "1a2e679e145fae8d"),
    "d2/s-convqa": ("9d6ad3c3984d3078", "edce2e98d53cb613"),
    "d2/s-longqa": ("98e4f8fd312d754f", "a09fde577bd4d81b"),
    "d2/s-math": ("11825d1fda8e21bd", "fcbece09c859628a"),
    "d2/s-mc": ("a29b8560d1663e9f", "b75986a2ff811d62"),
    "d2/s-mc-cot": ("759fafc2f9768002", "df69464d63779bf6"),
    "d2/s-request": ("b53d9435c21e7c8e", "3a1d212c7b67ac21"),
    "d2/self": ("bc55d6fa5e130e99", "2c3e3c5dbaad86e8"),
    "d2/web": ("fa940356be114016", "97a69559c7a387a7"),
    "d3": ("7975d74f408874b7", "b2751b81732e435e"),
    "d3/d3-long": ("04f46d80881be6de", "1dd0b202d348dcc0"),
    "d3/d3-long/long-align-long": ("28dee0039f93f1cb", "7530fa5ffcd2365e"),
    "d3/d3-long/passages-long": ("187050419e3bd1d5", "5919bfdfd4947dfe"),
    "d3/d3-long/prog-long": ("9a20a79d79cc688b", "cf1a2f694f30bff7"),
    "d3/d3-long/qa-long": ("2e80a994607992fd", "af3b0366fbb793e8"),
    "d3/d3-long/qa-long/drop-long": ("ab10b48a48e4d8f3", "b6c3b9ac543d1eb7"),
    "d3/d3-long/qa-long/musique-long": ("9c3c0e65eae91625", "2576981fee25bc40"),
    "d3/d3-long/qa-long/trivia-long": ("0a0e2033b5e5cd36", "250aa7aae8253b7d"),
    "d3/d3-long/swe-long": ("5a4bfabd1cd87bf8", "f7a6354ee9fa0a8e"),
    "d3/d3-medium": ("3ce3cd6441b6a501", "ac6a19a056c9fbc0"),
    "d3/d3-medium/long-align-medium": ("45cbb8f85b58f2e0", "cb2b327dd582c1ca"),
    "d3/d3-medium/passages-medium": ("7c63cc9ad4f0ea7d", "e50f954144c792ab"),
    "d3/d3-medium/prog-medium": ("0bccb4be1eec6ed8", "0a5ccb8a238d276a"),
    "d3/d3-medium/qa-medium": ("4ca88fc911c2f857", "15e6b63349f28bef"),
    "d3/d3-medium/qa-medium/drop-medium": ("9b9e2dca3411ea62", "24f1c48f03913528"),
    "d3/d3-medium/qa-medium/musique-medium": ("12639b4c5dfeafe5", "b1638b15ef1a57d0"),
    "d3/d3-medium/qa-medium/trivia-medium": ("d7373aa6171cc8f5", "8c7bca2a057df425"),
    "d3/d3-medium/swe-medium": ("9dacd7ad506186f9", "a3978d9cecbf9511"),
    "d3/d3-short": ("d5230d6095ec4042", "15f4c1783893b0c6"),
    "d3/d3-short/code-short": ("dca838282465a9b0", "fb69193a96f25218"),
    "d3/d3-short/d2-short": ("b8bd37d224528202", "ac46f2f71cbb48c3"),
    "d3/d3-short/d2-short/chat-short": ("887c49e564ef98b0", "c82a74d54d589026"),
    "d3/d3-short/d2-short/dialogue-short": ("d0c315bcd38bd221", "2e756dbf9531f9a4"),
    "d3/d3-short/d2-short/math-short": ("cf67d527992701f1", "cf921d4cc489b7b7"),
    "d3/d3-short/d2-short/mc-cot-short": ("1a3ac4c26c603080", "a25dce04e379db41"),
    "d3/d3-short/d2-short/mc-short": ("c674d9637c0fcc4d", "faeae027abe79177"),
    "d3/d3-short/d2-short/s-code-short": ("274ffe6325e33954", "1a2e679e145fae8d"),
    "d3/d3-short/d2-short/s-convqa-short": ("9d6ad3c3984d3078", "edce2e98d53cb613"),
    "d3/d3-short/d2-short/s-math-short": ("edc36b01105f4284", "fcbece09c859628a"),
    "d3/d3-short/d2-short/s-mc-cot-short": ("5a77bde1db7b5685", "7441385e96c3c670"),
    "d3/d3-short/d2-short/s-mc-short": ("5f4cc22806040e59", "3329d5b55ba2ddd6"),
    "d3/d3-short/d2-short/s-request-short": ("b53d9435c21e7c8e", "3a1d212c7b67ac21"),
    "d3/d3-short/d2-short/self-short": ("bc55d6fa5e130e99", "2c3e3c5dbaad86e8"),
    "d3/d3-short/d2-short/web-short": ("fa940356be114016", "97a69559c7a387a7"),
    "d3/d3-short/reasoning-short": ("c92031d24ec0a6cf", "82566835bf771fe5"),
    "d3/d3-short/wildchat-short": ("0b27f96097239d4b", "4ac79d19c770775f"),
    "dialogue": ("d0c315bcd38bd221", "2e756dbf9531f9a4"),
    "fineweb-edu": ("7396d7e5cb8dcdaf", "a026dc0279c1807a"),
    "format-mix": ("faf50d5f45284485", "ac46f2f71cbb48c3"),
    "format-mix/chat": ("887c49e564ef98b0", "c82a74d54d589026"),
    "format-mix/dialogue": ("d0c315bcd38bd221", "2e756dbf9531f9a4"),
    "format-mix/math": ("cf67d527992701f1", "cf921d4cc489b7b7"),
    "format-mix/mc": ("c674d9637c0fcc4d", "faeae027abe79177"),
    "format-mix/mc-cot": ("1a3ac4c26c603080", "a25dce04e379db41"),
    "format-mix/passages": ("e6d37f35efaeb455", "19963519b8780e13"),
    "format-mix/web": ("fa940356be114016", "97a69559c7a387a7"),
    "math": ("cf67d527992701f1", "cf921d4cc489b7b7"),
    "mc": ("c674d9637c0fcc4d", "faeae027abe79177"),
    "mc-cot": ("1a3ac4c26c603080", "a25dce04e379db41"),
    "passages": ("e6d37f35efaeb455", "19963519b8780e13"),
    "s-code": ("274ffe6325e33954", "1a2e679e145fae8d"),
    "s-convqa": ("9d6ad3c3984d3078", "edce2e98d53cb613"),
    "s-longqa": ("98e4f8fd312d754f", "a09fde577bd4d81b"),
    "s-math": ("11825d1fda8e21bd", "fcbece09c859628a"),
    "s-mc": ("a29b8560d1663e9f", "b75986a2ff811d62"),
    "s-mc-cot": ("759fafc2f9768002", "df69464d63779bf6"),
    "s-request": ("b53d9435c21e7c8e", "3a1d212c7b67ac21"),
    "self": ("bc55d6fa5e130e99", "2c3e3c5dbaad86e8"),
    "web": ("fa940356be114016", "97a69559c7a387a7"),
}


@pytest.mark.data
def test_corpora_pin_their_real_prompts(qwen: ModelText) -> None:
    got: dict[str, tuple[str, str]] = {}
    for name, make in sorted(corpora.corpora().items()):
        for path, part in _with_parts(name, make()):
            got[path] = _pin(part, qwen)
    assert got == REAL_PROMPT_DIGESTS, f"recopy only if intended: {got!r}"


def _with_parts(path: str, corpus: Corpus) -> Iterator[tuple[str, Corpus]]:
    yield path, corpus
    if isinstance(corpus, CorpusMixture):
        for part in corpus.parts:
            yield from _with_parts(f"{path}/{part.name}", part)


def _pin(corpus: Corpus, model: ModelText) -> tuple[str, str]:
    train, held = corpus.streams(model.tokenizer)
    pinned = (_digest(train, 16), _digest(held, 4))
    # Close dataset streams here. Reader threads still running at exit crash interpreter shutdown.
    for stream in (train, held):
        if isinstance(stream, Generator):
            stream.close()
    return pinned


# A PromptText's continuation and loss mask are part of the prompt it pins.
def _digest(stream: Iterator[list[int]], count: int) -> str:
    rows: list[object] = []
    for ids in islice(stream, count):
        if isinstance(ids, PromptText):
            rows.append((list(ids), ids.after, ids.scored))
        else:
            rows.append(ids)
    return hashlib.sha256(repr(rows).encode()).hexdigest()[:16]
