from pathlib import Path

import torch
from einops import rearrange

from kvrelay.evaluation.features import (
    FeatureWriter,
    feature_metadata,
    kv_summaries,
    load_summaries,
    saved_prompts,
)
from kvrelay.evaluation.records import json_hash
from kvrelay.kvcache import RoPE, SequenceKV

ROPE = RoPE(10_000.0)
LAYERS, TOKENS, HEADS, DIM = 2, 5, 3, 4


def _cache(seed: int) -> tuple[SequenceKV, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    size = (LAYERS, TOKENS, HEADS, DIM)
    plain = torch.randn(size, generator=generator)
    rotation = ROPE.at(torch.arange(TOKENS), DIM, torch.device("cpu"))
    rotated = torch.stack([rotation.apply(layer) for layer in plain])
    return SequenceKV(rotated, torch.randn(size, generator=generator)), plain


# Keys come back without RoPE, flattened over heads, at the last token.
def test_kv_summaries_undo_rope() -> None:
    kv, plain = _cache(0)
    summaries = kv_summaries(kv, ROPE)
    flat = rearrange(plain, "layer token head dim -> layer token (head dim)")
    torch.testing.assert_close(summaries["keys.last"], flat[:, -1], atol=1e-5, rtol=1e-5)
    values = rearrange(kv.values, "layer token head dim -> layer token (head dim)")
    torch.testing.assert_close(summaries["values.last"], values[:, -1])


# Summaries land in shards keyed by prompt hash, and a writer skips prompts already saved.
def test_writer_shards_and_skips_saved_prompts(tmp_path: Path) -> None:
    first, second = (1, 2, 3), (4, 5)
    writer = FeatureWriter(tmp_path, {"models": "m"}, ROPE)
    writer.add(first, _cache(0)[0])
    writer.add(first, _cache(1)[0])
    writer.add(second, _cache(2)[0])
    writer.flush()
    assert saved_prompts(tmp_path) == {json_hash(list(first)), json_hash(list(second))}
    assert feature_metadata(tmp_path) == {"models": "m"}
    rows, lasts = load_summaries(tmp_path, "keys.last")
    expected = kv_summaries(_cache(0)[0], ROPE)["keys.last"].bfloat16()
    torch.testing.assert_close(lasts[rows[json_hash(list(first))]], expected)

    again = FeatureWriter(tmp_path, {"models": "m"}, ROPE)
    again.add(second, _cache(3)[0])
    again.flush()
    assert len(list(tmp_path.glob("summaries-*"))) == 1
