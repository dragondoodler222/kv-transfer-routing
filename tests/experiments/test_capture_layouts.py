import json
from collections.abc import Iterator
from typing import Any, cast

import pytest
import torch
from torch import Tensor

from experiments.captures import (
    BENCHMARK_SUITES,
    BENCHMARKS,
    PACKED,
    find_capture,
    grouped_prompts,
    split_prompts,
)
from experiments.config import load_pair
from experiments.context import Context
from experiments.data.corpora import corpora

NO_TOKENIZER = cast(Any, None)


class ListCorpus:
    name = "lists"

    def __init__(self, training: list[list[int]], held: list[list[int]]) -> None:
        self.training, self.held = training, held

    def metadata(self) -> dict[str, str]:
        return {}

    def prompts(self, tokenizer: Any) -> Iterator[list[int]]:
        return iter(self.training)

    def streams(self, tokenizer: Any) -> tuple[Iterator[list[int]], Iterator[list[int]]]:
        return iter(self.training), iter(self.held)

    def datasets(self) -> dict[str, bool]:
        return {}


def test_grouped_prompts_number_the_smallest_group_first() -> None:
    tensors, metadata = grouped_prompts({"large": {(3, 4, 5), (1, 2)}, "small": {(1, 2)}})
    assert {key: tensor.tolist() for key, tensor in tensors.items()} == {
        "bench.0.source": [1, 2],
        "bench.1.source": [3, 4, 5],
        "task.large": [0, 1],
        "task.small": [0],
    }
    assert tensors["bench.1.source"].dtype == torch.int32
    assert tensors["task.large"].dtype == torch.int64
    assert metadata == {"prompts": "2", "tokens": "5"}


def test_split_prompts_fill_the_token_budget_then_the_held_out_count() -> None:
    def entry(ids: list[int]) -> dict[str, Tensor] | None:
        if ids[0] < 0:
            return None
        return {"source": torch.tensor(ids), "target": torch.tensor(ids * 2)}

    data = ListCorpus([[1], [-1], [2], [3]], [[7], [-7], [8], [9]])
    tensors, metadata = split_prompts(data, NO_TOKENIZER, 4, 2, entry)
    assert metadata == {
        "keys": json.dumps(["train.0", "train.1", "held.0", "held.1"]),
        "tokens": "4",
        "train_prompts": "2",
        "held_prompts": "2",
    }
    assert tensors["train.1.source"].tolist() == [2]
    assert tensors["held.1.target"].tolist() == [8, 8]
    with pytest.raises(SystemExit, match="ran out before 100 training tokens"):
        split_prompts(data, NO_TOKENIZER, 100, 0, entry)
    with pytest.raises(SystemExit, match="ran out before 9 held-out prompts"):
        split_prompts(data, NO_TOKENIZER, 1, 9, entry)


def test_capture_names_pick_their_layout() -> None:
    context = Context(load_pair("qwen3-1.7b-32b"))
    data = next(iter(corpora()))
    layout, capture, _ = find_capture(context, f"serve-{data}-tokens64", count=8)
    assert (layout, capture.name) == (PACKED, f"serve-{data}-tokens64")
    assert capture.identity["prompt_tokens"] == "64"
    assert "device" not in capture.identity
    suites = list(BENCHMARK_SUITES)
    for name, members in BENCHMARK_SUITES.items():
        layout, capture, _ = find_capture(context, f"{name}_limit5")
        assert (layout, capture.name) == (BENCHMARKS, f"{name}_limit5")
        checked = {key for key in capture.identity if key.startswith("task.")}
        assert checked == {f"task.{task}" for task in members}
        _, one, _ = find_capture(context, name, tasks=[members[0]])
        assert [key for key in one.identity if key.startswith("task.")] == [f"task.{members[0]}"]
    other = BENCHMARK_SUITES[suites[1]][0]
    with pytest.raises(SystemExit, match="has no tasks"):
        find_capture(context, suites[0], tasks=[other])
    with pytest.raises(SystemExit, match="give a count"):
        find_capture(context, f"serve-{data}-tokens64")
    with pytest.raises(SystemExit, match="takes no count"):
        find_capture(context, suites[0], count=3)
    with pytest.raises(SystemExit, match="by no task"):
        find_capture(context, f"serve-{data}-tokens64", count=8, tasks=[other])
    with pytest.raises(SystemExit, match="unknown corpora"):
        find_capture(context, "serve-nothing-tokens64", count=8)
    with pytest.raises(SystemExit, match="names no single kind"):
        find_capture(context, "nothing")
