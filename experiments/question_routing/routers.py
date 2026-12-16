# Router math, free of models and files: ridge and nearest-neighbour predictors cross-fitted over
# question groups, the routing rules, and score-against-cost frontiers. Each question has one column
# per option (of utilities, costs and scores); a router sends it to one option.

import zlib
from collections.abc import Callable

import numpy as np
from einops import rearrange
from jaxtyping import Float, Int, Shaped

type Predict = Callable[[Float[np.ndarray, "row feature"]], Float[np.ndarray, "row target"]]
# A routing's cost as a share of the reference, its macro score, and each option's share of
# questions.
type Point = tuple[float, float, list[float]]

ALPHAS = np.logspace(-2, 5, 15)
FOLDS = 5
# Cost penalties swept per frontier, as multiples of the scale where cost and utility trade evenly.
PENALTIES = np.concatenate([[0.0], np.logspace(-4, 3, 200)])
# Neighbour counts a k-nearest-neighbour router chooses among, by inner cross-validation.
NEIGHBOURS = (4, 8, 16, 32, 64, 128, 256)


# Ridge regression of each target column, on standardized features, with its own strength chosen
# by generalized cross-validation from one SVD, which torch runs on a GPU when there is one.
# Returns a function predicting new rows.
def ridge(x: Float[np.ndarray, "row feature"], y: Float[np.ndarray, "row target"]) -> Predict:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean, std = x.mean(0), x.std(0) + 1e-8
    z = torch.from_numpy((x - mean) / std).to(device)
    u, s, vt = torch.linalg.svd(z, full_matrices=False)
    targets = torch.from_numpy(y).to(device)
    centered = targets - targets.mean(0)
    projected = u.T @ centered
    best = torch.full((targets.shape[1],), torch.inf, dtype=z.dtype, device=device)
    weights = torch.zeros((vt.shape[1], targets.shape[1]), dtype=z.dtype, device=device)
    for alpha in ALPHAS:
        shrink = s / (s**2 + alpha)
        fitted = u @ ((s * shrink)[:, None] * projected)
        freedom = float((s**2 / (s**2 + alpha)).sum())
        gcv = ((centered - fitted) ** 2).mean(0) / (1 - freedom / len(y)) ** 2
        better = gcv < best
        best[better] = gcv[better]
        weights[:, better] = vt.T @ (shrink[:, None] * projected[:, better])
    solved = weights.cpu().numpy()
    intercept = targets.mean(0).cpu().numpy()

    def predict(rows: Float[np.ndarray, "row feature"]) -> Float[np.ndarray, "row target"]:
        return ((rows - mean) / std) @ solved + intercept

    return predict


def _folds(groups: list[str]) -> Int[np.ndarray, " row"]:
    return np.array([zlib.crc32(group.encode()) % FOLDS for group in groups])


# Out-of-fold predictions: each question's from a ridge fit on the folds without its group, so
# correlated questions (an MMLU subject's shared few-shot prefix) never predict each other.
def cross_fit(
    x: Float[np.ndarray, "question feature"],
    y: Float[np.ndarray, "question target"],
    groups: list[str],
) -> Float[np.ndarray, "question target"]:
    folds = _folds(groups)
    predicted = np.empty(y.shape)
    for fold in range(FOLDS):
        held = folds == fold
        predicted[held] = ridge(x[~held], y[~held])(x[held])
    return predicted


# Out-of-fold k-nearest-neighbour regression of every column of `y`: each question's prediction is
# the mean of its k most cosine-similar questions among the folds without its group, standardized
# by those folds. Each fold picks k by squared error over the other folds, each predicted from the
# rest. Returns the predictions and each fold's k.
def knn_cross_fit(
    x: Float[np.ndarray, "question feature"],
    y: Float[np.ndarray, "question target"],
    groups: list[str],
) -> tuple[Float[np.ndarray, "question target"], list[int]]:
    folds = _folds(groups)
    predicted = np.empty_like(y)
    chosen: list[int] = []
    for fold in range(FOLDS):
        held = folds == fold
        errors = np.zeros(len(NEIGHBOURS))
        for inner in set(range(FOLDS)) - {fold}:
            fit, tried = ~held & (folds != inner), folds == inner
            means = _neighbour_means(x[fit], y[fit], x[tried])
            errors += ((means - y[tried][:, None]) ** 2).sum((0, 2))
        best = int(errors.argmin())
        chosen.append(NEIGHBOURS[best])
        predicted[held] = _neighbour_means(x[~held], y[~held], x[held])[:, best]
    return predicted, chosen


# The mean of `y` over each query's k nearest training rows by cosine similarity, for every k in
# NEIGHBOURS. Ties beyond the largest k are broken arbitrarily. Torch puts the similarities on a
# GPU when there is one.
def _neighbour_means(
    train: Float[np.ndarray, "train feature"],
    y: Float[np.ndarray, "train target"],
    query: Float[np.ndarray, "query feature"],
) -> Float[np.ndarray, "query k target"]:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean, std = train.mean(0), train.std(0) + 1e-8

    def unit(rows: Float[np.ndarray, "row feature"]) -> torch.Tensor:
        z = torch.from_numpy(((rows - mean) / std).astype(np.float32)).to(device)
        return z / (z.norm(dim=1, keepdim=True) + 1e-8)

    keys, most = unit(train), min(NEIGHBOURS[-1], len(train))
    ks = torch.tensor(np.minimum(np.array(NEIGHBOURS), most), device=device)
    labels = torch.from_numpy(y).to(device)
    out = np.empty((len(query), len(NEIGHBOURS), y.shape[1]))
    # Chunks bound the similarity matrix to a few hundred MB.
    for start in range(0, len(query), 2048):
        similarity = unit(query[start : start + 2048]) @ keys.T
        ranked = similarity.topk(most, dim=1).indices
        sums = labels[ranked].cumsum(1)
        out[start : start + 2048] = (sums[:, ks - 1] / ks[None, :, None]).cpu().numpy()
    return out


# The macro score of sending question i to option choice[i]: each benchmark's mean, averaged.
def macro(
    score: Float[np.ndarray, "question option"],
    choice: Int[np.ndarray, " question"],
    benchmark: Shaped[np.ndarray, " question"],
) -> float:
    got = score[np.arange(len(choice)), choice]
    return float(np.mean([got[benchmark == b].mean() for b in np.unique(benchmark)]))


# Every penalty's routing. Each question goes to the option maximizing its utility, weighted so the
# sum is the macro score, less the penalty times its expected cost. `actual` cost scores a route.
# `unit` is the expected and actual total of a common reference, so routers that pay differently
# share one scale.
def sweep(
    utility: Float[np.ndarray, "question option"],
    expected: Float[np.ndarray, "question option"],
    actual: Float[np.ndarray, "question option"],
    score: Float[np.ndarray, "question option"],
    benchmark: Shaped[np.ndarray, " question"],
    unit: tuple[float, float],
) -> list[Point]:
    value = _value(utility, benchmark)
    rows = np.arange(len(score))
    points: list[Point] = []
    for penalty in PENALTIES:
        choice = (value - penalty * expected / unit[0]).argmax(1)
        points.append(_point(choice, actual[rows, choice].sum() / unit[1], score, benchmark))
    return points


# Every penalty's two-stage routing over branches, each a model that prefills the prompt, and the
# options each then offers. Before any prefill, a question takes the branch whose best option has
# the most `early` utility less the penalty times its expected cost; after that branch's prefill,
# the option with the most `late` utility less the same penalty. Option shares are over the
# flattened (branch, option) pairs.
def sweep_two_stage(
    early: Float[np.ndarray, "question branch option"],
    late: Float[np.ndarray, "question branch option"],
    expected: Float[np.ndarray, "question branch option"],
    actual: Float[np.ndarray, "question branch option"],
    score: Float[np.ndarray, "question branch option"],
    benchmark: Shaped[np.ndarray, " question"],
    unit: tuple[float, float],
) -> list[Point]:
    branches = score.shape[1]

    def valued(utility: Float[np.ndarray, "question branch option"]) -> np.ndarray:
        flat = rearrange(utility, "question branch option -> question (branch option)")
        value = _value(flat, benchmark)
        return rearrange(
            value, "question (branch option) -> question branch option", branch=branches
        )

    early_value, late_value = valued(early), valued(late)
    flat_score = rearrange(score, "question branch option -> question (branch option)")
    rows = np.arange(len(score))
    points: list[Point] = []
    for penalty in PENALTIES:
        paid = penalty * expected / unit[0]
        branch = (early_value - paid).max(2).argmax(1)
        option = (late_value[rows, branch] - paid[rows, branch]).argmax(1)
        spent = actual[rows, branch, option].sum() / unit[1]
        points.append(_point(branch * score.shape[2] + option, spent, flat_score, benchmark))
    return points


# Utilities weighted by 1 / their benchmark's size, so summing a routing's gives its macro score,
# over their spread, so penalties share one scale across routers.
def _value(
    utility: Float[np.ndarray, "question option"], benchmark: Shaped[np.ndarray, " question"]
) -> Float[np.ndarray, "question option"]:
    counts = {b: int((benchmark == b).sum()) for b in np.unique(benchmark)}
    weight = np.array([1 / counts[b] for b in benchmark])[:, None]
    return weight * utility / (float(np.ptp(utility)) or 1.0)


def _point(
    choice: Int[np.ndarray, " question"],
    spent: float,
    score: Float[np.ndarray, "question option"],
    benchmark: Shaped[np.ndarray, " question"],
) -> Point:
    shares = np.bincount(choice, minlength=score.shape[1]) / len(choice)
    return float(spent), macro(score, choice, benchmark), shares.tolist()


# The points no cheaper point beats, cheapest first: the frontier a budget can reach.
def envelope(points: list[Point]) -> list[Point]:
    frontier: list[Point] = []
    for point in sorted(points, key=lambda p: (p[0], -p[1])):
        if not frontier or point[1] > frontier[-1][1]:
            frontier.append(point)
    return frontier


# The best score a frontier reaches within each budget (cost share), or NaN below its cheapest.
def at_budgets(frontier: list[Point], budgets: list[float]) -> list[float]:
    reached: list[float] = []
    for budget in budgets:
        within = [score for spent, score, _ in frontier if spent <= budget + 1e-9]
        reached.append(max(within, default=float("nan")))
    return reached
