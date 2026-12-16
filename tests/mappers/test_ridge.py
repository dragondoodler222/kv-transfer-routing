from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from einops import rearrange
from safetensors import safe_open
from scipy.linalg import lstsq, polar

from helpers import rotate, tiny_config
from kvrelay.kvcache import RoPE, SequenceKV
from kvrelay.mappers import gather_kv_positions
from kvrelay.mappers.residual import LowRankResidual
from kvrelay.mappers.ridge import RidgeMapper
from kvrelay.mappers.ridge_fit import (
    RidgeFit,
    RidgeStats,
    _damped_cov_sqrt,  # pyright: ignore[reportPrivateUsage]
)
from kvrelay.models import ModelShape
from verify.benchmarks import map_cache

CPU = torch.device("cpu")
SOURCE = ModelShape.of(tiny_config(num_hidden_layers=3))
TARGET = ModelShape.of(
    tiny_config(
        hidden_size=96,
        num_hidden_layers=2,
        num_attention_heads=6,
        num_key_value_heads=3,
        head_dim=16,
        rope_parameters={"rope_type": "default", "rope_theta": 5e5},
    )
)
SOURCE_WIDTH = SOURCE.kv_heads * SOURCE.head_dim
TARGET_WIDTH = TARGET.kv_heads * TARGET.head_dim
LAYERS = [[0, 2], [1, 2]]
_gen = torch.Generator().manual_seed(0)
MAPS = torch.randn(2, 2, 2 * SOURCE_WIDTH, TARGET_WIDTH, generator=_gen) / SOURCE_WIDTH**0.5
BIASES = torch.randn(2, 2, TARGET_WIDTH, generator=_gen)


def _pair(tokens: int, seed: int, offset: float = 1.0) -> tuple[SequenceKV, SequenceKV]:
    gen = torch.Generator().manual_seed(seed)
    pos = torch.arange(tokens)
    caches: list[list[torch.Tensor]] = [[], []]
    for kind in range(2):
        src = (
            torch.randn((SOURCE.layers, tokens, SOURCE.kv_heads, SOURCE.head_dim), generator=gen)
            + offset
        )
        flat = rearrange(src, "layer token head dim -> token layer (head dim)")
        tgt = torch.stack(
            [
                flat[:, chosen].flatten(1) @ MAPS[kind, layer]
                + BIASES[kind, layer]
                + 0.01 * torch.randn(tokens, TARGET_WIDTH, generator=gen)
                for layer, chosen in enumerate(LAYERS)
            ]
        )
        tgt = rearrange(tgt, "layer token (head dim) -> layer token head dim", head=TARGET.kv_heads)
        if kind == 0:
            src = torch.stack([rotate(s, pos, SOURCE.rope) for s in src])
            tgt = torch.stack([rotate(t, pos, TARGET.rope) for t in tgt])
        caches[0].append(src)
        caches[1].append(tgt)
    return SequenceKV(*caches[0]), SequenceKV(*caches[1])


def _fit(seeds: range) -> RidgeFit:
    fit = RidgeFit.zeros(SOURCE, TARGET, CPU)
    for seed in seeds:
        fit.add(*_pair(64, seed))
    return fit


def _direct_features(cache: SequenceKV, keys: bool, rope: RoPE) -> torch.Tensor:
    pos = torch.arange(cache.tokens)
    tensor = cache.keys if keys else cache.values
    layers = [rope.invert(t, pos) if keys else t for t in tensor]
    return torch.stack([rearrange(t, "token head dim -> token (head dim)") for t in layers], 1)


def _layer_major(
    mapper: RidgeMapper,
    sources: list[SequenceKV],
    indices: list[torch.Tensor],
    positions: list[torch.Tensor],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    source, target = mapper.source, mapper.target
    device, dtype = mapper.key_weight.device, mapper.key_weight.dtype
    keys = gather_kv_positions([s.keys for s in sources], indices)
    if source.rotary:
        rot = source.rope.at(torch.cat(indices), source.head_dim, device)
        keys = torch.stack([rot.invert(layer) for layer in keys])
    keys = keys.to(dtype)
    values = gather_kv_positions([s.values for s in sources], indices).to(dtype)
    rot = target.rope.at(torch.cat(positions), target.head_dim, device)
    mapped: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer in range(target.layers):
        chosen = mapper.selected[layer]
        kx = rearrange(keys[chosen], "k token head dim -> token (k head dim)")
        vx = rearrange(values[chosen], "k token head dim -> token (k head dim)")
        k = (kx @ mapper.key_weight[layer]).float() + mapper.key_bias[layer]
        v = (vx @ mapper.value_weight[layer]).float() + mapper.value_bias[layer]
        k = rot.apply(
            rearrange(k, "token (head dim) -> token head dim", head=target.kv_heads)
        ).bfloat16()
        mapped.append(
            (k, rearrange(v, "token (head dim) -> token head dim", head=target.kv_heads).bfloat16())
        )
    return mapped


def _random_mapper(
    source: ModelShape,
    selected: list[list[int]],
    dtype: torch.dtype,
    *,
    target: ModelShape = TARGET,
    device: torch.device = CPU,
    scale: float = 1.0,
    seed: int = 1,
) -> RidgeMapper:
    gen = torch.Generator().manual_seed(seed)
    features, width = (
        len(selected[0]) * source.kv_heads * source.head_dim,
        target.kv_heads * target.head_dim,
    )
    tensors = [
        torch.randn((target.layers, features, width), generator=gen) * scale,
        torch.randn((target.layers, width), generator=gen) * scale,
        torch.randn((target.layers, features, width), generator=gen) * scale,
        torch.randn((target.layers, width), generator=gen) * scale,
    ]
    return RidgeMapper(source, target, torch.tensor(selected), *tensors).to(device, dtype)


def test_stats_fit_recolor_and_roundtrip(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(0)
    x, y = torch.randn(300, 3, 4, generator=gen) + 5, torch.randn(300, 2, 4, generator=gen) - 3
    stats = RidgeStats.zeros((3, 4), (2, 4), CPU)
    for chunk in range(3):
        stats.add(x[chunk * 100 : (chunk + 1) * 100], y[chunk * 100 : (chunk + 1) * 100])
    xs, ys = x[:, [0, 2]].flatten(1).double(), y[:, [1]].flatten(1).double()
    joint = torch.cov(torch.cat([xs, ys], 1).T, correction=0)
    torch.testing.assert_close(stats.cov_xx([0, 2]), joint[:8, :8])
    torch.testing.assert_close(stats.cov_xy([0, 2], [1]), joint[:8, 8:])
    torch.testing.assert_close(stats.var_y([1]), joint[8:, 8:].diagonal())
    torch.testing.assert_close(stats.cov_yy(1), joint[8:, 8:])
    torch.testing.assert_close(stats.mean_x([0, 2]), xs.mean(0))
    torch.testing.assert_close(stats.mean_y([1]), ys.mean(0))

    fit = _fit(range(4))
    for recolor in (False, True):
        mapper = fit.mapper(k=2, lam=0.1, recolor=recolor)
        assert [sorted(row) for row in mapper.selected.tolist()] == LAYERS
        for layer, chosen in enumerate(mapper.selected.tolist()):
            w = mapper.value_weight[layer].double()
            b = mapper.value_bias[layer].double()
            if not recolor:
                cov_xx, cov_xy = fit.values.cov_xx(chosen), fit.values.cov_xy(chosen, [layer])
                expected = torch.linalg.solve(
                    cov_xx + 0.1 * torch.eye(len(cov_xx), dtype=torch.float64), cov_xy
                )
                torch.testing.assert_close(w, expected, atol=1e-5, rtol=1e-4)
                torch.testing.assert_close(
                    b,
                    fit.values.mean_y([layer]) - fit.values.mean_x(chosen) @ expected,
                    atol=1e-4,
                    rtol=1e-4,
                )
                assert (w.T @ cov_xx @ w).trace() < fit.values.cov_yy(layer).trace()
            else:
                torch.testing.assert_close(
                    w.T @ fit.values.cov_xx(chosen) @ w,
                    fit.values.cov_yy(layer),
                    atol=0.05,
                    rtol=0.05,
                )
                torch.testing.assert_close(
                    fit.values.mean_x(chosen) @ w + b,
                    fit.values.mean_y([layer]),
                    atol=1e-4,
                    rtol=1e-4,
                )

    path = tmp_path / "ridge.safetensors"
    mapper = fit.mapper(k=2, lam=0.1)
    mapper.save(path)
    loaded = RidgeMapper.load(path)
    assert (loaded.source, loaded.target) == (SOURCE, TARGET)
    for name in ("selected", "key_weight", "key_bias", "value_weight", "value_bias"):
        torch.testing.assert_close(getattr(loaded, name), getattr(mapper, name))

    rec = _fit(range(16)).mapper(k=2, lam=1e-4)
    first, second = _pair(64, seed=98), _pair(64, seed=99)
    pos = [torch.arange(20, 50), torch.arange(0, 10)]
    for layer in range(TARGET.layers):
        k, v = rec.prepare([first[0], second[0]], pos, pos).layer(layer)
        torch.testing.assert_close(
            k.float(),
            torch.cat([first[1].keys[layer][pos[0]], second[1].keys[layer][pos[1]]]),
            atol=0.05,
            rtol=0.02,
        )
        torch.testing.assert_close(
            v.float(),
            torch.cat([first[1].values[layer][pos[0]], second[1].values[layer][pos[1]]]),
            atol=0.05,
            rtol=0.02,
        )


@pytest.mark.parametrize("constant_heads", [False, True])
def test_layer_scores_match_direct_fits(constant_heads: bool) -> None:
    pairs = [_pair(64, seed) for seed in range(4)]
    fit = RidgeFit.zeros(SOURCE, TARGET, CPU)
    if constant_heads:
        for _, target in pairs:
            target.values[0, :, 1] = 0.3
            target.values[1] = 0.0
    for pair in pairs:
        fit.add(*pair)
    scores = fit.layer_scores(0.1)
    assert bool(scores.isfinite().all())

    expected = torch.zeros(SOURCE.layers, TARGET.layers, dtype=torch.float64)
    for is_key in (True, False):
        x = torch.cat([_direct_features(s, is_key, SOURCE.rope) for s, _ in pairs]).double()
        y = torch.cat([_direct_features(t, is_key, TARGET.rope) for _, t in pairs]).double()
        x, y = x - x.mean(0), y - y.mean(0)
        flat_y = rearrange(y, "token layer width -> token (layer width)")
        for layer in range(SOURCE.layers):
            cxx = x[:, layer].T @ x[:, layer] / len(x)
            w = torch.linalg.solve(
                cxx + 0.1 * torch.eye(len(cxx), dtype=torch.float64),
                x[:, layer].T @ flat_y / len(x),
            )
            by_h = "token (layer head dim) -> layer head (token dim)"
            kw = {"layer": TARGET.layers, "head": TARGET.kv_heads}
            err = rearrange(flat_y - x[:, layer] @ w, by_h, **kw).square().sum(-1)
            var = rearrange(flat_y, by_h, **kw).square().sum(-1)
            r2 = torch.where(var > 0, 1 - err / var, 0.0)
            expected[layer] += r2.sum(-1) / (var > 0).sum(-1).clamp(min=1) / 2
    torch.testing.assert_close(scores, expected, atol=1e-6, rtol=1e-5)
    if constant_heads:
        torch.testing.assert_close(
            fit.single_layer_r2(fit.values, 0.1)[:, 1], torch.zeros(3, dtype=torch.float64)
        )


@pytest.mark.parametrize("pairs", [None, [(i + 1, i) for i in range(0, 60, 3)]])
def test_stride_pairs_and_feature_sources(pairs: list[tuple[int, int]] | None) -> None:
    source, target = _pair(64, seed=0)
    fit = RidgeFit.zeros(SOURCE, TARGET, CPU)
    fit.add(source, target, stride=2, pairs=pairs)
    if pairs is None:
        s: slice | list[int] = slice(None, None, 2)
        t: slice | list[int] = slice(None, None, 2)
        count = 32
    else:
        rows = pairs[::2]
        s, t, count = [i for i, _ in rows], [j for _, j in rows], len(rows)
    expected = RidgeFit.zeros(SOURCE, TARGET, CPU)
    expected.values.add(
        _direct_features(source, False, SOURCE.rope)[s],
        _direct_features(target, False, TARGET.rope)[t],
    )
    expected.keys.add(
        _direct_features(source, True, SOURCE.rope)[s],
        _direct_features(target, True, TARGET.rope)[t],
    )
    for name in ("keys", "values"):
        assert getattr(fit, name).n == getattr(expected, name).n == count
        torch.testing.assert_close(getattr(fit, name).sum_xy, getattr(expected, name).sum_xy)

    if pairs is None:
        gen = torch.Generator().manual_seed(0)
        features = ModelShape.features(layers=2, width=24, vocab=10)
        x = torch.randn(2, 256, 1, 24, generator=gen)
        maps = torch.randn(48, TARGET_WIDTH, generator=gen) / 48**0.5
        y = rearrange(
            rearrange(x, "layer token 1 width -> token (layer width)") @ maps,
            "token (head dim) -> token head dim",
            head=TARGET.kv_heads,
        )
        pos = torch.arange(256)
        keys, values = (
            torch.stack([rotate(y, pos, TARGET.rope)] * TARGET.layers),
            torch.stack([y] * TARGET.layers),
        )
        ffit = RidgeFit.zeros(features, TARGET, CPU)
        assert ffit.shares_x
        assert ffit.values.sum_xx is ffit.keys.sum_xx
        ffit.add(SequenceKV.from_features(x), SequenceKV(keys, values))
        mk, mv = (
            ffit.mapper(k=2, lam=1e-6).prepare([SequenceKV.from_features(x)], [pos], [pos]).layer(0)
        )
        torch.testing.assert_close(mk.float(), keys[0], atol=0.05, rtol=0.05)
        torch.testing.assert_close(mv.float(), values[0], atol=0.05, rtol=0.05)
        with pytest.raises(ValueError, match="one tensor"):
            ffit.add(SequenceKV(x, x.clone()), SequenceKV(keys, values))


def test_validation_and_gather(tmp_path: Path) -> None:
    fit = RidgeFit.zeros(SOURCE, TARGET, CPU)
    fit.add(*_pair(8, seed=1), pairs=[])
    assert fit.keys.n == fit.values.n == 0
    with pytest.raises(ValueError, match="no tokens"):
        fit.mapper(k=2, lam=0.1)
    fit.add(*_pair(8, seed=1))
    with pytest.raises(ValueError, match="at least one source layer"):
        fit.mapper(k=0, lam=0.1)
    stats = RidgeStats.zeros((2, 3), (1, 4), CPU)
    with pytest.raises(ValueError, match="don't fit"):
        stats.add(torch.randn(5, 2, 4), torch.randn(5, 1, 4))
    assert stats.n == 0
    with pytest.raises(ValueError, match="positive definite"):
        _damped_cov_sqrt(torch.zeros(3, 3, dtype=torch.float64))

    mapper = _fit(range(2)).mapper(k=2, lam=0.1)
    path = tmp_path / "ridge.safetensors"
    replace(
        mapper,
        **{
            n: getattr(mapper, n)[..., :-1]
            for n in ("key_weight", "key_bias", "value_weight", "value_bias")
        },
    ).save(path)
    with pytest.raises(ValueError, match="key_weight"):
        RidgeMapper.load(path)
    replace(mapper, selected=mapper.selected + SOURCE.layers).save(path)
    with pytest.raises(ValueError, match="selected"):
        RidgeMapper.load(path)
    bad = replace(mapper)
    object.__setattr__(bad, "selected", torch.tensor([0, 1]))
    with pytest.raises(ValueError, match="dimensions"):
        bad.check()
    with pytest.raises(ValueError, match="at least one source layer"):
        replace(mapper, selected=torch.empty((TARGET.layers, 0), dtype=torch.int64)).check()

    source = _pair(8, seed=1)[0]
    extra = SequenceKV(
        torch.cat([source.keys, source.keys[:1]]), torch.cat([source.values, source.values[:1]])
    )
    for call, msg in (
        (lambda: mapper.prepare([extra], [torch.arange(8)], [torch.arange(8)]), "source cache"),
        (lambda: mapper.prepare([], [], []), "at least one source"),
        (lambda: mapper.prepare([source], [torch.arange(3)], []), "position tensors"),
        (lambda: mapper.prepare([source], [torch.arange(3)], [torch.arange(2)]), "for 2 positions"),
        (lambda: gather_kv_positions([], []), "nothing"),
    ):
        with pytest.raises(ValueError, match=msg):
            call()
    caches = [torch.randn(2, 5, 1, 3), torch.randn(2, 4, 1, 3)]
    idx = [torch.tensor([4, 0]), torch.tensor([1, 2, 3])]
    assert torch.equal(
        gather_kv_positions(caches, idx),
        torch.cat([caches[0][:, idx[0]], caches[1][:, idx[1]]], dim=1),
    )


def test_token_major_chunked_zero_tokens_and_fold() -> None:
    rotary = [
        SequenceKV(s.keys.bfloat16(), s.values.bfloat16())
        for s in (_pair(12, 5)[0], _pair(12, 6)[0])
    ]
    indices = [torch.tensor([7, 2, 11, 0]), torch.tensor([3, 4, 5])]
    positions = [torch.tensor([9, 1, 4, 2]), torch.tensor([0, 6, 8])]
    features = ModelShape.features(layers=3, width=8, vocab=10)
    captured = [
        SequenceKV.from_features(x)
        for s in (7, 8)
        for x in [torch.randn(3, 12, 1, 8, generator=torch.Generator().manual_seed(s)).bfloat16()]
    ]
    for shape, sources in ((SOURCE, rotary), (features, captured)):
        for selected in ([[2, 0], [1, 2]], [[0, 1, 2], [0, 1, 2]], [[0, 1, 2], [2, 1, 0]]):
            for dtype in (torch.bfloat16, torch.float32):
                mapper = _random_mapper(shape, selected, dtype)
                prepared = mapper.prepare(sources, indices, positions)
                for layer, (wk, wv) in enumerate(_layer_major(mapper, sources, indices, positions)):
                    k, v = prepared.layer(layer)
                    assert torch.equal(k, wk)
                    assert torch.equal(v, wv)

    empty = torch.empty(0, dtype=torch.long)
    ek, ev = (
        _random_mapper(SOURCE, [[2, 0], [1, 2]], torch.bfloat16)
        .prepare([_pair(4, 9)[0]], [empty], [empty])
        .layer(0)
    )
    assert ek.shape == ev.shape == (0, TARGET.kv_heads, TARGET.head_dim)

    src_f = ModelShape.features(layers=2, width=8, vocab=10)
    tgt5 = replace(TARGET, layers=5)
    m5 = _random_mapper(src_f, [[0, 1]] * 5, torch.bfloat16, target=tgt5, seed=11)
    x = torch.randn(2, 10, 1, 8, generator=torch.Generator().manual_seed(12)).bfloat16()
    s5, i5, p5 = (
        [SequenceKV.from_features(x)],
        [torch.tensor([4, 1, 7, 0, 9])],
        [torch.tensor([0, 2, 5, 3, 8])],
    )
    prep5, exp5 = m5.prepare(s5, i5, p5), _layer_major(m5, s5, i5, p5)
    for layer in (0, 1, 2, 3, 4, 1, 4, 0):
        k, v = prep5.layer(layer)
        assert torch.equal(k, exp5[layer][0])
        assert torch.equal(v, exp5[layer][1])

    res = LowRankResidual(m5.to(CPU, torch.float32), rank=2, seed=3)
    with torch.no_grad():
        res.up.fill_(0.25)
    folded = res.fold_into_ridge()
    fp, fe = folded.prepare(s5, i5, p5), _layer_major(folded, s5, i5, p5)
    for layer in range(5):
        k, v = fp.layer(layer)
        assert torch.equal(k, fe[layer][0])
        assert torch.equal(v, fe[layer][1])


def test_ridge_and_recolor_match_scipy_oracles() -> None:
    src = ModelShape.features(layers=1, width=6, vocab=10)
    tgt = ModelShape.features(layers=1, width=4, vocab=10)
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(1, 160, 1, 6, generator=gen) * 0.5 + 1.2
    y_v = (
        x[0, :, 0] @ torch.randn(6, 4, generator=gen)
        + torch.randn(4, generator=gen)
        + 0.1 * torch.randn(160, 4, generator=gen)
    )
    y_k = rotate(y_v[:, None], torch.arange(160), tgt.rope)[None]
    fit = RidgeFit.zeros(src, tgt, CPU)
    fit.add(SequenceKV.from_features(x), SequenceKV(y_k, y_v[None, :, None]), stride=1)

    xa, yv = x[0, :, 0].double().numpy(), y_v.double().numpy()
    mx, my = xa.mean(0), yv.mean(0)
    xc, yc = xa - mx, yv - my
    lam = 0.05
    w_ref, *_ = lstsq(
        np.vstack([xc, np.sqrt(lam * len(xc)) * np.eye(6)]), np.vstack([yc, np.zeros((6, 4))])
    )
    ridge = fit.mapper(k=1, lam=lam, recolor=False)
    for w, b in (
        (ridge.value_weight[0], ridge.value_bias[0]),
        (ridge.key_weight[0], ridge.key_bias[0]),
    ):
        np.testing.assert_allclose(w.numpy(), w_ref, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(b.numpy(), my - mx @ w_ref, atol=1e-4, rtol=1e-4)

    sx, sy, sxy = (xc.T @ xc) / len(xc), (yc.T @ yc) / len(yc), (xc.T @ yc) / len(xc)
    sx += 1e-3 * np.trace(sx) / sx.shape[0] * np.eye(sx.shape[0])
    sy += 1e-3 * np.trace(sy) / sy.shape[0] * np.eye(sy.shape[0])
    ex, vx = np.linalg.eigh(sx)
    ey, vy = np.linalg.eigh(sy)
    sx_ih = vx @ np.diag(1.0 / np.sqrt(ex)) @ vx.T
    sy_h = vy @ np.diag(np.sqrt(ey)) @ vy.T
    sy_ih = vy @ np.diag(1.0 / np.sqrt(ey)) @ vy.T
    u, _ = polar(sx_ih @ sxy @ sy_ih)
    w_rec = sx_ih @ u @ sy_h
    recolor = fit.mapper(k=1, lam=lam, recolor=True)
    for w, b in (
        (recolor.value_weight[0], recolor.value_bias[0]),
        (recolor.key_weight[0], recolor.key_bias[0]),
    ):
        np.testing.assert_allclose(w.numpy(), w_rec, atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(b.numpy(), my - mx @ w_rec, atol=1e-3, rtol=1e-3)


def test_key_scale_roundtrip_and_norm(tmp_path: Path) -> None:
    mapper = _random_mapper(SOURCE, [[2, 0], [1, 2]], torch.float32, seed=21)
    scale = torch.linspace(0.5, 2.0, TARGET.layers * TARGET.head_dim).reshape(
        TARGET.layers, TARGET.head_dim
    )
    scale[0, 2] = 1e-5
    path = tmp_path / "knorm.safetensors"
    replace(mapper, key_scale=scale).save(path)
    loaded = RidgeMapper.load(path)
    assert loaded.key_scale is not None
    assert torch.equal(loaded.key_scale, scale)

    with pytest.raises(ValueError, match="key_scale"):
        replace(mapper, key_scale=torch.ones(TARGET.layers, TARGET.head_dim + 1)).check()
    with pytest.raises(ValueError, match="non-finite"):
        replace(
            mapper, key_scale=torch.full((TARGET.layers, TARGET.head_dim), float("nan"))
        ).check()

    raw = _pair(6, seed=22)[0]
    src = SequenceKV(raw.keys.bfloat16(), raw.values.bfloat16())
    idx, pos = [torch.tensor([0, 2, 4])], [torch.tensor([1, 3, 5])]
    got_k, got_v = loaded.prepare([src], idx, pos).layer(0)
    plain_k, plain_v = mapper.prepare([src], idx, pos).layer(0)
    assert torch.equal(got_v, plain_v)
    assert not torch.equal(got_k, plain_k)
    unrot = TARGET.rope.at(pos[0], TARGET.head_dim, CPU).invert(got_k.float())
    kept = scale[0].abs() >= 0.1 * scale[0].abs().median()
    assert not bool(kept[2])
    rms = ((unrot[..., kept] / scale[0][kept]).pow(2).mean(dim=-1) + TARGET.rms_eps).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=2e-2, rtol=2e-2)

    with safe_open(str(path), framework="pt") as f:
        expected_shapes = {
            "selected": [TARGET.layers, 2],
            "key_weight": [TARGET.layers, 2 * SOURCE_WIDTH, TARGET_WIDTH],
            "key_bias": [TARGET.layers, TARGET_WIDTH],
            "value_weight": [TARGET.layers, 2 * SOURCE_WIDTH, TARGET_WIDTH],
            "value_bias": [TARGET.layers, TARGET_WIDTH],
            "key_scale": [TARGET.layers, TARGET.head_dim],
        }
        assert set(f.keys()) == set(expected_shapes)
        for name, shape in expected_shapes.items():
            tensor = f.get_tensor(name)
            assert list(tensor.shape) == shape
            if name == "selected":
                assert tensor.dtype == torch.int64
            else:
                assert tensor.dtype == torch.float32
                assert bool(torch.isfinite(tensor).all())
    vk, vv = map_cache(path, src.keys[:, idx[0]], src.values[:, idx[0]], idx[0], pos[0])
    torch.testing.assert_close(vk[0].bfloat16(), got_k)
    torch.testing.assert_close(vv[0].bfloat16(), got_v)


@pytest.mark.gpu
def test_cuda_bf16_mapping_matches_reference() -> None:
    cuda = torch.device("cuda")
    tgt = ModelShape.of(
        tiny_config(
            "qwen3",
            hidden_size=512,
            num_hidden_layers=5,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=128,
        )
    )
    # Shared features (1 layer).
    f_src = ModelShape.features(layers=1, width=128, vocab=10)
    m_feat = _random_mapper(
        f_src, [[0]] * 5, torch.bfloat16, target=tgt, device=cuda, scale=0.1, seed=21
    )
    x = torch.randn(1, 32, 1, 128, generator=torch.Generator().manual_seed(22)).to(
        cuda, torch.bfloat16
    )
    idx = [torch.tensor([0, 5, 11, 20, 31, 3, 17], device=cuda)]
    pos = [torch.tensor([0, 12, 128, 511, 4096, 10000, 15000], device=cuda)]
    prep, exp = (
        m_feat.prepare([SequenceKV.from_features(x)], idx, pos),
        _layer_major(m_feat, [SequenceKV.from_features(x)], idx, pos),
    )
    for layer in range(5):
        k, v = prep.layer(layer)
        assert k.dtype == v.dtype == torch.bfloat16
        torch.testing.assert_close(k, exp[layer][0], atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(v, exp[layer][1], atol=2e-2, rtol=2e-2)

    # Separate rotary KV with selected source layers + key_scale.
    r_src = ModelShape.of(
        tiny_config(
            "qwen3",
            hidden_size=512,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=128,
        )
    )
    chosen = [[0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
    scale = torch.linspace(0.5, 2.0, 5 * 128).reshape(5, 128)
    scale[0, 5] = 1e-5
    base = replace(
        _random_mapper(r_src, chosen, torch.float32, target=tgt, scale=0.05, seed=31),
        key_scale=scale,
    )
    gen = torch.Generator().manual_seed(32)
    k0, v0 = (
        torch.randn(4, 24, 4, 128, generator=gen).bfloat16(),
        torch.randn(4, 24, 4, 128, generator=gen).bfloat16(),
    )
    k1, v1 = (
        torch.randn(4, 16, 4, 128, generator=gen).bfloat16(),
        torch.randn(4, 16, 4, 128, generator=gen).bfloat16(),
    )
    idx2 = [torch.tensor([0, 5, 11, 23]), torch.tensor([1, 7, 15])]
    pos2 = [torch.tensor([0, 12, 128, 4096]), torch.tensor([10, 511, 10000])]
    ref = base.prepare([SequenceKV(k0, v0), SequenceKV(k1, v1)], idx2, pos2)
    k0g, k1g = k0.to(cuda), k1.to(cuda)
    k0_orig, k1_orig = k0g.clone(), k1g.clone()
    gpu = base.to(cuda, torch.bfloat16).prepare(
        [SequenceKV(k0g, v0.to(cuda)), SequenceKV(k1g, v1.to(cuda))],
        [i.to(cuda) for i in idx2],
        [p.to(cuda) for p in pos2],
    )
    assert torch.equal(k0g, k0_orig)
    assert torch.equal(k1g, k1_orig)
    for layer in range(5):
        gk, gv = gpu.layer(layer)
        rk, rv = ref.layer(layer)
        assert gk.dtype == gv.dtype == torch.bfloat16
        torch.testing.assert_close(gk.cpu(), rk, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(gv.cpu(), rv, atol=3e-2, rtol=3e-2)


def test_gather_autograd_copy_and_range_bounds() -> None:
    x = torch.randn(2, 6, 1, 4, requires_grad=True)
    idx = [torch.tensor([1, 2, 3])]
    got = gather_kv_positions([x], idx, copy=True, ranges=[(1, 4)])
    assert got.requires_grad
    assert got.data_ptr() != x[:, 1:4].data_ptr()
    got.sum().backward()
    assert x.grad is not None
    assert x.grad[:, 1:4].eq(1).all()
    with pytest.raises(ValueError, match="range"):
        gather_kv_positions([x.detach()], idx, ranges=[(1, 5)])
    with pytest.raises(ValueError, match="range"):
        gather_kv_positions([x.detach()], idx, ranges=[(4, 7)])
