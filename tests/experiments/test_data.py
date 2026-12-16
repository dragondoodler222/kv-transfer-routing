import random
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import transformers
from huggingface_hub.errors import (
    LocalEntryNotFoundError,
    OfflineModeIsEnabled,
    RemoteEntryNotFoundError,
)
from test_corpora import FakeCorpus, PooledFakeCorpus

from experiments.context import (
    _generation_eos,  # pyright: ignore[reportPrivateUsage]
)
from experiments.data.corpora import corpus
from experiments.data.d3 import (
    _arithmetic_chain_task,  # pyright: ignore[reportPrivateUsage]
    _tracking_task,  # pyright: ignore[reportPrivateUsage]
    by_prompts,
)
from kvrelay.alignment import TokenAlignment
from kvrelay.corpus import PromptText, length_bounded
from kvrelay.training.residual_fit import FitExample, interleave_by_length, scored_mask

NO_TOKENIZER = cast(Any, None)


def _fake_config(
    monkeypatch: pytest.MonkeyPatch, cause: BaseException | None = None, eos: Any = None
) -> None:
    def from_pretrained(*_: Any, **__: Any) -> SimpleNamespace:
        if cause is not None:
            raise OSError("couldn't load generation_config.json") from cause
        return SimpleNamespace(eos_token_id=eos)

    monkeypatch.setattr(transformers.GenerationConfig, "from_pretrained", from_pretrained)


@pytest.mark.parametrize(
    "cause",
    [
        LocalEntryNotFoundError("not in the cache"),
        OfflineModeIsEnabled("offline"),
        ConnectionError("network down"),
    ],
)
def test_unfetched_generation_configs_raise(
    monkeypatch: pytest.MonkeyPatch, cause: BaseException
) -> None:
    _fake_config(monkeypatch, cause)
    with pytest.raises(OSError, match=r"generation_config\.json") as raised:
        _generation_eos("org/model", "0" * 40)
    assert raised.value.__cause__ is cause


def test_absent_generation_configs_give_none(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*_: Any, **__: Any) -> None:
        raise OSError("repo does not appear to have a file named generation_config.json")

    monkeypatch.setattr(transformers.GenerationConfig, "from_pretrained", missing)
    assert _generation_eos("org/model", "0" * 40) is None
    resp = SimpleNamespace(status_code=404, headers={}, request=None)
    _fake_config(monkeypatch, RemoteEntryNotFoundError("404", response=resp))  # pyright: ignore[reportArgumentType]
    assert _generation_eos("org/model", "0" * 40) is None
    _fake_config(monkeypatch, eos=[128001, 128008, 128009])
    assert _generation_eos("org/model", "0" * 40) == [128001, 128008, 128009]


def test_d3_mixture_stratification_mask_and_tasks() -> None:
    short, long = FakeCorpus("short", 0, 20, length=2), FakeCorpus("long", 100, 20, length=100)
    taken = list(by_prompts("mix", (short, 3.0), (long, 1.0)).prompts(NO_TOKENIZER))[:16]
    assert (sum(len(x) == 2 for x in taken), sum(len(x) == 100 for x in taken)) == (12, 4)

    bounded = length_bounded(
        by_prompts(
            "m", (FakeCorpus("s", 0, 5, length=3), 1.0), (FakeCorpus("l", 10, 5, length=10), 1.0)
        ),
        5,
        12,
        "-big",
    )
    assert all(5 <= len(x) <= 12 for x in bounded.prompts(NO_TOKENIZER))
    tr, he = length_bounded(PooledFakeCorpus("p", 0, 4, held=100), 1, 2).streams(NO_TOKENIZER)
    assert (list(tr), list(he)) == ([[0], [1], [2], [3]], [[100], [101], [102], [103]])

    def ex(n: int) -> FitExample:
        ids = [1] * n
        return FitExample(ids, TokenAlignment(tuple(ids), n - 1, 0, tuple(range(n - 1))), n - 1)

    items = (
        [ex(500) for _ in range(48)] + [ex(8000) for _ in range(8)] + [ex(24000) for _ in range(8)]
    )
    order = interleave_by_length(items)
    assert sorted(order) == list(range(len(items)))
    for start in range(0, 64, 16):
        chunk = [items[i] for i in order[start : start + 16]]
        assert (
            sum(len(e.target) <= 4096 for e in chunk),
            sum(4096 < len(e.target) <= 16384 for e in chunk),
            sum(len(e.target) > 16384 for e in chunk),
        ) == (12, 2, 2)

    batch = [
        FitExample(
            [1, 2, 3],
            TokenAlignment((1, 2, 3), 2, 0, (0, 1)),
            2,
            continuation=[4, 5, 6],
            scored=[True, False, True],
        ),
        FitExample(
            [1, 2, 3],
            TokenAlignment((1, 2, 3), 2, 0, (0, 1)),
            2,
            continuation=[4, 5, 6],
            scored=None,
        ),
    ]
    real = torch.tensor([[True, True, True], [True, True, False]])
    assert torch.equal(
        scored_mask(batch, real), torch.tensor([[True, False, True], [True, True, False]])
    )

    notes, qas = _tracking_task(random.Random(0))
    assert len(notes) >= 10
    assert len(qas) == 5
    a_notes, a_qas = _arithmetic_chain_task(random.Random(0))
    assert len(a_notes) == 10
    assert len(a_qas) == 5
    assert all(ans.lstrip("-").isdigit() for _, ans in a_qas)

    c = corpus("d3")
    assert c.name == "d3"
    assert not any(
        "quality" in k.lower() or "quality" in v.lower() for k, v in c.metadata().items()
    )
    t = PromptText([1, 2, 3], [4, 5], [True, False])
    assert (list(t), t.after, t.scored) == ([1, 2, 3], [4, 5], [True, False])
