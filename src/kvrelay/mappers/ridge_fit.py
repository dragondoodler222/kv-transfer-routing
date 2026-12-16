# Offline Ridge and HeteroFold Recolor fitting from streamed source/target SequenceKV pairs.

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, cast

import torch
from einops import rearrange, repeat
from jaxtyping import Float, Int
from torch import Tensor

from kvrelay.kvcache import RoPE, Rotation, SequenceKV
from kvrelay.models import ModelShape

if TYPE_CHECKING:
    from kvrelay.mappers.ridge import RidgeMapper

type Solve = Callable[[list[int], int], Float[Tensor, "feature tgt_width"]]


# Running fp32 sums shifted by the first nonempty batch's mean so covariances stay accurate in fp32.
@dataclass(slots=True)
class RidgeStats:
    shift_x: Float[Tensor, "src_layer src_width"]
    shift_y: Float[Tensor, "tgt_layer tgt_width"]
    sum_x: Float[Tensor, "src_layer src_width"]
    sum_y: Float[Tensor, "tgt_layer tgt_width"]
    sum_xx: Float[Tensor, "src_layer src_width src_layer src_width"]
    sum_xy: Float[Tensor, "src_layer src_width tgt_layer tgt_width"]
    sum_yy_layers: Float[Tensor, "tgt_layer tgt_width tgt_width"]
    n: int = 0

    # With `shared`, values alias keys' sums; call add() on keys first and pass x_added=True.
    @staticmethod
    def zeros(
        x: tuple[int, int],
        y: tuple[int, int],
        device: torch.device,
        shared: "RidgeStats | None" = None,
    ) -> "RidgeStats":
        def z(*shape: int) -> Tensor:
            return torch.zeros(shape, dtype=torch.float32, device=device)

        return RidgeStats(
            shift_x=z(*x) if shared is None else shared.shift_x,
            shift_y=z(*y),
            sum_x=z(*x) if shared is None else shared.sum_x,
            sum_y=z(*y),
            sum_xx=z(*x, *x) if shared is None else shared.sum_xx,
            sum_xy=z(*x, *y),
            sum_yy_layers=z(*y, y[1]),
        )

    def add(
        self,
        x: Float[Tensor, "token src_layer src_width"],
        y: Float[Tensor, "token tgt_layer tgt_width"],
        x_added: bool = False,
    ) -> None:
        if torch.get_float32_matmul_precision() != "highest":
            raise RuntimeError("ridge sums need full fp32 matmuls")
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"{x.shape[0]} source tokens but {y.shape[0]} target tokens")
        if x.shape[1:] != self.sum_x.shape or y.shape[1:] != self.sum_y.shape:
            raise ValueError(f"features {x.shape} and {y.shape} don't fit the sums")
        if x.dtype != torch.float32 or y.dtype != torch.float32:
            raise ValueError(f"features must be fp32, got {x.dtype} and {y.dtype}")
        if x.shape[0] == 0:
            return
        if self.n == 0:
            if not x_added:
                self.shift_x.copy_(x.mean(0))
            self.shift_y.copy_(y.mean(0))
        x = x - self.shift_x
        y = y - self.shift_y
        self.n += x.shape[0]
        if not x_added:
            self.sum_x += x.sum(0)
        self.sum_y += y.sum(0)
        flat_x = rearrange(x, "token layer width -> token (layer width)")
        flat_y = rearrange(y, "token layer width -> token (layer width)")
        if not x_added:
            rearrange(self.sum_xx, "l1 w1 l2 w2 -> (l1 w1) (l2 w2)").addmm_(flat_x.T, flat_x)
        rearrange(self.sum_xy, "l1 w1 l2 w2 -> (l1 w1) (l2 w2)").addmm_(flat_x.T, flat_y)
        self.sum_yy_layers += torch.einsum("tli,tlj->lij", y, y)

    def mean_x(self, layers: Sequence[int]) -> Float[Tensor, " feature"]:
        return self._mean(self.shift_x, self.sum_x, layers)

    def mean_y(self, layers: Sequence[int]) -> Float[Tensor, " feature"]:
        return self._mean(self.shift_y, self.sum_y, layers)

    def cov_xx(self, layers: Sequence[int]) -> Float[Tensor, "feature feature"]:
        i = self._index(layers)
        return _covariance(
            _select_layer_blocks(self.sum_xx, i, i), self.sum_x[i], self.sum_x[i], self.n
        )

    def cov_xy(
        self, x_layers: Sequence[int], y_layers: Sequence[int]
    ) -> Float[Tensor, "x_feature y_feature"]:
        i, j = self._index(x_layers), self._index(y_layers)
        return _covariance(
            _select_layer_blocks(self.sum_xy, i, j), self.sum_x[i], self.sum_y[j], self.n
        )

    def cov_yy(self, layer: int) -> Float[Tensor, "width width"]:
        mean = self.sum_y[layer].double() / self.n
        return (self.sum_yy_layers[layer].double() / self.n).addr_(mean, mean, alpha=-1)

    def var_y(self, layers: Sequence[int]) -> Float[Tensor, " feature"]:
        i = self._index(layers)
        mean = self.sum_y[i].double() / self.n
        diag = self.sum_yy_layers[i].diagonal(dim1=-2, dim2=-1).double()
        return (diag / self.n - mean * mean).flatten()

    def _mean(
        self,
        shift: Float[Tensor, "layer width"],
        total: Float[Tensor, "layer width"],
        layers: Sequence[int],
    ) -> Float[Tensor, " feature"]:
        i = self._index(layers)
        return (shift[i].double() + total[i].double() / self.n).flatten()

    def _index(self, layers: Sequence[int]) -> Int[Tensor, " layer"]:
        return torch.tensor(list(layers), device=self.sum_x.device)


@dataclass(slots=True)
class RidgeFit:
    source: ModelShape
    target: ModelShape
    keys: RidgeStats
    values: RidgeStats

    @staticmethod
    def zeros(source: ModelShape, target: ModelShape, device: torch.device) -> "RidgeFit":
        x = (source.layers, source.kv_heads * source.head_dim)
        y = (target.layers, target.kv_heads * target.head_dim)
        keys = RidgeStats.zeros(x, y, device)
        values = RidgeStats.zeros(x, y, device, shared=None if source.rotary else keys)
        return RidgeFit(source, target, keys, values)

    @property
    def shares_x(self) -> bool:
        return self.values.sum_xx is self.keys.sum_xx

    def add(
        self,
        source: SequenceKV,
        target: SequenceKV,
        stride: int = 1,
        pairs: Sequence[tuple[int, int]] | None = None,
    ) -> None:
        if stride < 1:
            raise ValueError(f"stride must be positive, got {stride}")
        if self.shares_x and source.keys is not source.values:
            raise ValueError("a source without RoPE must give one tensor as its keys and values")
        if pairs is None:
            if source.tokens != target.tokens:
                raise ValueError("source and target caches must cover the same tokens")
            source_rows: slice | Tensor = slice(None, None, stride)
            target_rows: slice | Tensor = source_rows
        else:
            kept = pairs[::stride]
            if not kept:
                return
            index = torch.tensor(kept, device=source.keys.device).T
            source_rows, target_rows = index[0], index[1]
        source_keys = _features(
            source.keys, self.source.rope if self.source.rotary else None, source_rows
        )
        self.keys.add(source_keys, _features(target.keys, self.target.rope, target_rows))
        target_values = _features(target.values, None, target_rows)
        if self.shares_x:
            self.values.add(source_keys, target_values, x_added=True)
        else:
            self.values.add(_features(source.values, None, source_rows), target_values)

    def layer_scores(self, lam: float) -> Float[Tensor, "src_layer tgt_layer"]:
        return (self.single_layer_r2(self.keys, lam) + self.single_layer_r2(self.values, lam)) / 2

    def single_layer_r2(
        self, stats: RidgeStats, lam: float
    ) -> Float[Tensor, "src_layer tgt_layer"]:
        targets = range(self.target.layers)
        var_y = stats.var_y(targets)
        by_head = "(layer head dim) -> layer head dim"
        heads = {"layer": self.target.layers, "head": self.target.kv_heads}
        variance = rearrange(var_y, by_head, **heads).sum(-1)
        # Exclude near-constant heads (< 1e-12 * E[y^2]) so 0/0 never turns mean R^2 into NaN.
        mean_y = stats.mean_y(targets)
        varies = variance > 1e-12 * rearrange(var_y + mean_y * mean_y, by_head, **heads).sum(-1)
        counted = varies.sum(-1).clamp(min=1)
        scores: list[Tensor] = []
        for layer in range(self.source.layers):
            cov_xy = stats.cov_xy([layer], targets)
            w = _solve_linear(stats.cov_xx([layer]), cov_xy, lam)
            mse = var_y - (w * cov_xy).sum(0) - lam * (w * w).sum(0)
            r2 = torch.where(varies, 1 - rearrange(mse, by_head, **heads).sum(-1) / variance, 0.0)
            scores.append(r2.sum(-1) / counted)
        return torch.stack(scores)

    def mapper(self, k: int, lam: float, recolor: bool = False) -> "RidgeMapper":
        from kvrelay.mappers.ridge import RidgeMapper

        if k < 1:
            raise ValueError(f"each target layer must read at least one source layer, got k={k}")
        if self.keys.n == 0:
            raise ValueError("the fit has no tokens")
        if k >= self.source.layers:
            every = torch.arange(self.source.layers, device=self.keys.sum_x.device)
            selected = repeat(every, "k -> layer k", layer=self.target.layers)
        else:
            selected = self.layer_scores(lam).topk(k, dim=0).indices.T
        if recolor:
            selected = selected.sort(dim=1).values
        layers = cast(list[list[int]], selected.tolist())  # pyright: ignore[reportUnknownMemberType]

        def make_solver(stats: RidgeStats) -> Solve:
            if recolor:
                return partial(
                    _solve_recolor, stats, {}, Counter(tuple(sources) for sources in layers)
                )
            return partial(_solve_ridge, stats, lam)

        key_weight, key_bias = _fit_layers(self.keys, layers, make_solver(self.keys))
        value_weight, value_bias = _fit_layers(self.values, layers, make_solver(self.values))
        return RidgeMapper(
            self.source, self.target, selected, key_weight, key_bias, value_weight, value_bias
        )


def _select_layer_blocks(
    sums: Float[Tensor, "a_layer a_width b_layer b_width"],
    a: Int[Tensor, " a"],
    b: Int[Tensor, " b"],
) -> Float[Tensor, "a a_width b b_width"]:
    return rearrange(sums[a[:, None], :, b[None, :]], "a b a_width b_width -> a a_width b b_width")


def _covariance(
    sum_ab: Float[Tensor, "a_layer a_width b_layer b_width"],
    sum_a: Float[Tensor, "a_layer a_width"],
    sum_b: Float[Tensor, "b_layer b_width"],
    n: int,
) -> Float[Tensor, "a_feature b_feature"]:
    mean_a, mean_b = sum_a.double().flatten() / n, sum_b.double().flatten() / n
    cov = rearrange(
        sum_ab, "a_layer a_width b_layer b_width -> (a_layer a_width) (b_layer b_width)"
    ).to(torch.float64, copy=True)
    return cov.div_(n).addr_(mean_a, mean_b, alpha=-1)


def _solve_linear(
    cov_xx: Float[Tensor, "x_feature x_feature"],
    cov_xy: Float[Tensor, "x_feature y_feature"],
    lam: float,
) -> Float[Tensor, "x_feature y_feature"]:
    cov_xx.diagonal().add_(lam)
    # LU rather than Cholesky: weak ridge can leave fp64 cov_xx barely non-PD.
    return cast(Tensor, torch.linalg.solve(cov_xx, cov_xy))  # pyright: ignore[reportUnknownMemberType]


# Compute cos/sin over all positions before slicing so saved fits reproduce bit-for-bit.
def _features(
    tensor: Float[Tensor, "layer cached head dim"], rope: RoPE | None, rows: slice | Tensor
) -> Float[Tensor, "token layer width"]:
    x = rearrange(tensor[:, rows].float(), "layer token head dim -> token (layer head) dim")
    if rope is not None:
        every = rope.at(
            torch.arange(tensor.shape[1], device=tensor.device),
            tensor.shape[-1],
            tensor.device,
        )
        x = Rotation(every.cos[rows], every.sin[rows]).invert(x)
    x = rearrange(x, "token (layer head) dim -> token layer (head dim)", layer=len(tensor))
    return x.contiguous() if isinstance(rows, Tensor) else x


def _fit_layers(
    stats: RidgeStats, layers: list[list[int]], solve: Solve
) -> tuple[Float[Tensor, "tgt_layer feature tgt_width"], Float[Tensor, "tgt_layer tgt_width"]]:
    weights: list[Tensor] = []
    biases: list[Tensor] = []
    for layer, sources in enumerate(layers):
        w = solve(sources, layer)
        weights.append(w.float())
        biases.append((stats.mean_y([layer]) - stats.mean_x(sources) @ w).float())
    return torch.stack(weights), torch.stack(biases)


def _solve_ridge(
    stats: RidgeStats, lam: float, sources: list[int], layer: int
) -> Float[Tensor, "feature tgt_width"]:
    return _solve_linear(stats.cov_xx(sources), stats.cov_xy(sources, [layer]), lam)


# HeteroFold Recolor: W = Sx^-1/2 U Q^T Sy^1/2 where U L Q^T = SVD(Sx^-1/2 Sxy Sy^-1/2).
def _solve_recolor(
    stats: RidgeStats,
    x_whitened: dict[tuple[int, ...], Tensor],
    remaining: Counter[tuple[int, ...]],
    sources: list[int],
    layer: int,
) -> Float[Tensor, "feature tgt_width"]:
    key = tuple(sources)
    if key not in x_whitened:
        x_whitened[key], _ = _damped_cov_sqrt(stats.cov_xx(sources))
    x_inv = x_whitened[key]
    remaining[key] -= 1
    if remaining[key] <= 0:
        del x_whitened[key]
    y_inv, y_root = _damped_cov_sqrt(stats.cov_yy(layer))
    u, _, q_t = torch.linalg.svd(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        x_inv @ stats.cov_xy(sources, [layer]) @ y_inv, full_matrices=False
    )
    return x_inv @ cast(Tensor, u) @ cast(Tensor, q_t) @ y_root


def _damped_cov_sqrt(
    cov: Float[Tensor, "feature feature"],
) -> tuple[Float[Tensor, "feature feature"], Float[Tensor, "feature feature"]]:
    cov.diagonal().add_(1e-3 * cov.diagonal().mean())
    values, vectors = torch.linalg.eigh(cov)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    values = cast(Tensor, values)
    if not bool((values > 0).all()):
        raise ValueError("a covariance isn't positive definite after its ridge")
    root = values.sqrt()
    vecs = cast(Tensor, vectors)
    return (vecs / root) @ vecs.T, (vecs * root) @ vecs.T
