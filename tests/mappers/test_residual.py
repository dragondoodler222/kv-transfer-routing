from dataclasses import replace

import pytest
import torch
from einops import rearrange
from test_ridge import CPU, _fit, _pair

from kvrelay.mappers.residual import (
    LowRankResidual,
    _low_rank_project,  # pyright: ignore[reportPrivateUsage]
)


def _mapped(mapper: object, tokens: int = 16) -> list[tuple[torch.Tensor, torch.Tensor]]:
    source, _ = _pair(tokens, seed=50)
    layers = mapper.prepare([source], [torch.arange(tokens)], [torch.arange(tokens)])  # type: ignore[attr-defined]
    return [layers.layer(layer) for layer in range(2)]


@pytest.mark.parametrize(
    ("recolor", "with_scale", "train_bias"),
    [(False, False, False), (False, True, False), (True, False, True)],
)
def test_starts_at_ridge_and_folds(recolor: bool, with_scale: bool, train_bias: bool) -> None:
    ridge = _fit(range(4)).mapper(2, 1e-2, recolor=recolor)
    scale = (
        torch.linspace(0.5, 2.0, 2 * ridge.target.head_dim).reshape(2, -1) if with_scale else None
    )
    if scale is not None:
        ridge = replace(ridge, key_scale=scale)
    residual = LowRankResidual(ridge, rank=3, train_bias=train_bias)
    expected_params = ["down", "up", "bias"] if train_bias else ["down", "up"]
    assert [name for name, _ in residual.named_parameters()] == expected_params
    for got, expected in zip(_mapped(residual), _mapped(ridge), strict=True):
        torch.testing.assert_close(got, expected)
    with torch.no_grad():
        residual.up.normal_(std=0.05)
        if residual.bias is not None:
            residual.bias.normal_(std=0.1)
    folded = residual.fold_into_ridge()
    assert folded.key_scale is scale
    for got, served in zip(_mapped(residual), _mapped(folded), strict=True):
        torch.testing.assert_close(got[0].float(), served[0].float(), atol=0.05, rtol=0.02)
        torch.testing.assert_close(got[1].float(), served[1].float(), atol=0.05, rtol=0.02)


def test_down_projection_matches_gathered_features_and_validates_rank() -> None:
    ridge = _fit(range(4)).mapper(2, 1e-2)
    with pytest.raises(ValueError, match="rank"):
        LowRankResidual(ridge, rank=0)
    residual = LowRankResidual(ridge, rank=3)
    source, _ = _pair(16, seed=50)
    positions = torch.arange(16)
    layers = ridge.prepare_linear([source], [positions], [positions])
    for layer in range(2):
        chosen = ridge.selected[layer]
        gathered = rearrange(layers.keys[chosen], "k token head dim -> token (k head dim)")
        down = residual.down[0, layer]
        torch.testing.assert_close(
            _low_rank_project(layers.keys, down, chosen.tolist()), gathered.float() @ down
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_grads_flow_to_residual_and_source_kv(dtype: torch.dtype) -> None:
    from kvrelay.kvcache import SequenceKV

    ridge = _fit(range(4)).mapper(2, 1e-2, recolor=True).to(CPU, dtype)
    residual = LowRankResidual(ridge, rank=3, train_bias=True)
    source, _ = _pair(16, seed=51)
    src_k = source.keys.to(dtype).detach().requires_grad_(True)
    src_v = source.values.to(dtype).detach().requires_grad_(True)
    pos = torch.arange(16)
    k, v = residual.prepare([SequenceKV(src_k, src_v)], [pos], [pos]).layer(0)
    (k.float().square().sum() + v.float().square().sum()).backward()
    for tensor in (residual.up, residual.bias, src_k, src_v):
        assert tensor is not None
        assert tensor.grad is not None
        assert tensor.grad.abs().sum() > 0
    assert ridge.key_weight.device == CPU
