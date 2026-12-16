import pytest
import torch
from einops import rearrange
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, apply_rotary_pos_emb

from helpers import rotate, tiny_config
from kvrelay.kvcache import RoPE, SequenceKV
from kvrelay.models import ModelShape

ROPE = RoPE(1e6)


def test_rotate_matches_hf() -> None:
    torch.manual_seed(0)
    config = tiny_config("qwen3", max_position_embeddings=131_072, head_dim=128)
    keys = torch.randn(1, 4, 64, 128)
    positions = torch.randint(0, 131_072, (64,))
    cos, sin = Qwen3RotaryEmbedding(config)(keys, positions[None])  # pyright: ignore[reportArgumentType]
    expected, _ = apply_rotary_pos_emb(keys, keys, cos, sin)
    to_tokens = "1 head token dim -> token head dim"
    rotated = rotate(rearrange(keys, to_tokens), positions, ModelShape.of(config).rope)
    torch.testing.assert_close(rotated, rearrange(expected, to_tokens))


def test_invert_undoes_rotate() -> None:
    torch.manual_seed(0)
    keys = torch.randn(300, 4, 128)
    positions = torch.arange(300)
    torch.testing.assert_close(ROPE.invert(rotate(keys, positions, ROPE), positions), keys)


def test_rotate_slice_at_offset() -> None:
    torch.manual_seed(0)
    keys = torch.randn(300, 4, 128)
    positions = torch.arange(300)
    whole = rotate(keys, positions, ROPE)
    block = rotate(keys[128:192], positions[128:192], ROPE)
    torch.testing.assert_close(block, whole[128:192])


def test_sequence_kv_tokens_and_from_features() -> None:
    keys = torch.zeros(2, 10, 4, 8)
    assert SequenceKV(keys, torch.zeros_like(keys)).tokens == 10
    features = SequenceKV.from_features(keys)
    assert features.values is features.keys
    assert features.nbytes == keys.nbytes
    loaded = features.load(torch.device("cpu"))
    assert loaded.values is loaded.keys


def test_rejects_mismatched_keys_and_values() -> None:
    for keys, values in [
        (torch.zeros(2, 3, 4, 5), torch.zeros(2, 3, 4, 6)),
        (torch.zeros(3, 4, 5), torch.zeros(3, 4, 5)),
    ]:
        # jaxtyping's check, which runs only in tests, fires first.
        with pytest.raises((ValueError, TypeError)):
            SequenceKV(keys, values)


def test_rejects_keys_and_values_of_different_dtypes() -> None:
    keys = torch.zeros(2, 3, 4, 5)
    with pytest.raises(ValueError, match="bfloat16"):
        SequenceKV(keys, keys.bfloat16())
