from pathlib import Path

import pytest
import torch
from torch import Tensor

from helpers import CUDA, FAMILIES, Reference, tiny_config, tiny_model
from kvrelay.engine.dense.model import Attend, DenseModel, dense_attention

pytestmark = pytest.mark.gpu


def _save_checkpoint(path: Path, family: str, tied: bool) -> Path:
    torch.manual_seed(0)
    config = tiny_config(family, tie_word_embeddings=tied, head_dim=128)
    tiny_model(config).save_pretrained(path)
    return path


def _dense_attend(written: list[Tensor]) -> Attend:
    def attend(layer: int, queries: Tensor, keys: Tensor, values: Tensor) -> Tensor:
        written.append(keys.clone())
        attended = dense_attention(queries.float(), keys.float(), values.float(), causal=True)
        return attended.to(queries.dtype)

    return attend


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("tied", [True, False])
def test_matches_reference(tmp_path: Path, family: str, tied: bool) -> None:
    path = _save_checkpoint(tmp_path, family, tied)
    model, reference = DenseModel.load(path, CUDA), Reference(path)
    tokens = torch.randint(0, 97, (20,), device=CUDA)
    positions = torch.arange(20, dtype=torch.int32, device=CUDA)
    written: list[Tensor] = []
    with torch.no_grad():
        logits = model.logits(model(tokens, positions, _dense_attend(written)))
        expected, kv = reference(tokens)
    torch.testing.assert_close(logits, expected, atol=2e-2, rtol=2e-2)
    # Keys reach ~3 (~0.016 bf16 ULP), accumulated across projection, norm, and RoPE.
    for layer, keys in enumerate(written):
        torch.testing.assert_close(keys.float(), kv.keys[layer], atol=5e-2, rtol=2e-2)


def test_logits_keep_fp32_precision(tmp_path: Path) -> None:
    model = DenseModel.load(_save_checkpoint(tmp_path, FAMILIES[0], False), CUDA)
    assert model.lm_head is not None
    torch.manual_seed(0)
    weight = model.lm_head.weight.float()
    raw = torch.randn(8, model.shape.hidden, device=CUDA)
    hidden = (raw * 24 / (raw @ weight.T).abs().max()).bfloat16()
    expected = hidden.float() @ weight.T
    assert expected.abs().max() > 16
    graph = torch.cuda.CUDAGraph()
    with torch.no_grad():
        eager = model.logits(hidden)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            out = model.logits(hidden)
        graph.replay()
    for logits in (eager, out):
        assert logits.dtype == torch.float32
        torch.testing.assert_close(logits, expected, atol=1e-3, rtol=1e-4)


# 128-aligned dims exercise Blackwell's shuffled BlockMajorK TRT-LLM BF16 MoE path.
def test_wide_moe_matches_reference(tmp_path: Path) -> None:
    torch.manual_seed(0)
    config = tiny_config(
        "qwen3_moe",
        hidden_size=256,
        moe_intermediate_size=256,
        num_experts=16,
        num_experts_per_tok=4,
        head_dim=128,
        tie_word_embeddings=False,
    )
    tiny_model(config).save_pretrained(tmp_path)
    model, reference = DenseModel.load(tmp_path, CUDA), Reference(tmp_path)
    tokens = torch.randint(0, 97, (32,), device=CUDA)
    positions = torch.arange(32, dtype=torch.int32, device=CUDA)
    written: list[Tensor] = []
    with torch.no_grad():
        logits = model.logits(model(tokens, positions, _dense_attend(written)))
        expected, _ = reference(tokens)
    torch.testing.assert_close(logits, expected, atol=3e-2, rtol=3e-2)
