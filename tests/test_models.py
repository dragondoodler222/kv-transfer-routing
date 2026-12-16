import json
from dataclasses import asdict, replace
from typing import Any

import msgspec
import pytest

from helpers import tiny_config
from kvrelay.kvcache import RoPE
from kvrelay.models import ModelShape

QWEN3 = ModelShape(
    layers=3,
    heads=4,
    kv_heads=2,
    head_dim=32,
    hidden=64,
    intermediate=128,
    vocab=97,
    rms_eps=1e-6,
    rope=RoPE(1e6),
    qk_norm=True,
    tied_embeddings=True,
)


def test_shape_of_config() -> None:
    assert ModelShape.of(tiny_config(tie_word_embeddings=True)) == QWEN3


def test_shape_round_trips_through_json() -> None:
    moe = ModelShape.of(tiny_config("qwen3_moe"))
    for shape in (QWEN3, moe):
        for saved in (msgspec.json.encode(shape), json.dumps(asdict(shape))):
            assert msgspec.json.decode(saved, type=ModelShape) == shape
    # Legacy saved mapper headers include "llama3": null inside "rope".
    legacy = asdict(QWEN3)
    legacy["rope"] = {"theta": 1e6, "llama3": None}
    assert msgspec.json.decode(json.dumps(legacy), type=ModelShape) == QWEN3


@pytest.mark.parametrize(
    ("overrides", "name"),
    [
        (
            {"rope_parameters": {"rope_type": "linear", "rope_theta": 1e6, "factor": 2.0}},
            "rope_type",
        ),
        ({"use_sliding_window": True, "sliding_window": 8}, "use_sliding_window"),
        ({"attention_bias": True}, "attention_bias"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        (
            {
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 1e6,
                    "partial_rotary_factor": 0.5,
                }
            },
            "partial_rotary_factor",
        ),
    ],
)
def test_rejects_unsupported(overrides: dict[str, Any], name: str) -> None:
    with pytest.raises(ValueError, match=name):
        ModelShape.of(tiny_config(**overrides))


def test_shape_of_moe_config() -> None:
    shape = ModelShape.of(tiny_config("qwen3_moe", tie_word_embeddings=True))
    experts = {"experts": 8, "experts_per_token": 2, "expert_intermediate": 128}
    assert shape == replace(QWEN3, **experts, normalize_routing=True)
    assert shape.moe
    assert not QWEN3.moe


def test_rejects_dense_moe_layers() -> None:
    with pytest.raises(ValueError, match="mlp_only_layers"):
        ModelShape.of(tiny_config("qwen3_moe", mlp_only_layers=[1]))
