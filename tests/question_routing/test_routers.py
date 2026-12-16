import itertools

import numpy as np

from experiments.question_routing.routers import (
    PENALTIES,
    at_budgets,
    cross_fit,
    envelope,
    knn_cross_fit,
    ridge,
    sweep,
    sweep_two_stage,
)


def test_ridge_recovers_a_linear_target() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((400, 5))
    y = x @ np.array([[1.0], [-2.0], [0.0], [0.5], [3.0]]) + 4.0
    assert np.allclose(ridge(x, y)(x), y, atol=0.05)


# A group's questions are predicted only by fits without the group: a target that is pure group
# identity can't be learned out of fold.
def test_cross_fit_keeps_groups_out_of_their_own_fit() -> None:
    groups = [f"g{i // 10}" for i in range(500)]
    group = np.array([int(g[1:]) for g in groups])
    noise = np.random.default_rng(1).standard_normal(50)
    y = noise[group][:, None]
    x = np.concatenate([group[:, None].astype(float), np.eye(50)[group]], 1)
    predicted = cross_fit(x, y, groups)
    assert abs(np.corrcoef(predicted[:, 0], y[:, 0])[0, 1]) < 0.3


# With no penalty every question takes its best option, the cheaper on ties; a large penalty
# takes the cheapest.
def test_sweep_trades_score_for_cost() -> None:
    score = np.array([[0.0, 1.0], [1.0, 1.0], [0.0, 1.0], [1.0, 1.0]])
    cost = np.array([[1.0, 4.0]] * 4)
    benchmark = np.array(["a", "a", "b", "b"])
    points = sweep(score, cost, cost, score, benchmark, unit=(16.0, 16.0))
    assert points[0][:2] == (0.625, 1.0)
    assert min(points)[0] == 0.25
    frontier = envelope(points)
    assert [round(c, 3) for c, _, _ in frontier] == [0.25, 0.625]
    assert [s for _, s, _ in frontier] == [0.5, 1.0]
    assert at_budgets(frontier, [0.1, 0.3, 1.0])[1:] == [0.5, 1.0]


# Two clusters of directions with different scores: neighbours recover each cluster's score out of
# fold, and every fold's k stays below a cluster's size.
def test_knn_cross_fit_predicts_from_similar_questions() -> None:
    rng = np.random.default_rng(2)
    side = rng.integers(0, 2, 2000)
    x = np.where(side[:, None] == 1, 1.0, -1.0) * np.ones((2000, 8)) + rng.normal(0, 0.3, (2000, 8))
    y = np.stack([side, 1 - side], 1).astype(float)
    groups = [f"g{i // 4}" for i in range(2000)]
    predicted, ks = knn_cross_fit(x, y, groups)
    assert np.abs(predicted - y).max() < 1e-9
    assert len(ks) == 5


def _two_branches() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    score = rng.integers(0, 2, (6, 2, 3)).astype(float)
    cost = rng.uniform(1.0, 5.0, (6, 2, 3))
    benchmark = np.array(["a", "a", "a", "b", "b", "b"])
    return score, cost, benchmark


# With true scores in both stages, the two stages pick what one choice among every (branch,
# option) pair would, checked by brute force over all of them.
def test_two_stage_oracle_matches_brute_force() -> None:
    score, cost, benchmark = _two_branches()
    unit = (float(cost.sum()), float(cost.sum()))
    points = sweep_two_stage(score, score, cost, cost, score, benchmark, unit)
    counts = {b: int((benchmark == b).sum()) for b in benchmark}
    weight = np.array([1 / counts[b] for b in benchmark])
    pairs = list(itertools.product(range(2), range(3)))
    for penalty, (spent, macro, _) in zip(PENALTIES, points, strict=True):
        picked: list[tuple[int, int]] = []
        for question in range(len(score)):
            values = [
                weight[question] * score[question, b, o] / np.ptp(score)
                - penalty * cost[question, b, o] / unit[0]
                for b, o in pairs
            ]
            picked.append(pairs[int(np.argmax(values))])
        got = np.array([score[q, b, o] for q, (b, o) in enumerate(picked)])
        paid = sum(cost[q, b, o] for q, (b, o) in enumerate(picked))
        assert np.isclose(spent, paid / unit[1])
        assert np.isclose(macro, np.mean([got[benchmark == b].mean() for b in ("a", "b")]))


# Without a penalty, a question goes to its best-scoring branch and option.
def test_two_stage_without_penalty_takes_the_best_score() -> None:
    score, cost, benchmark = _two_branches()
    unit = (float(cost.sum()), float(cost.sum()))
    _, macro, _ = sweep_two_stage(score, score, cost, cost, score, benchmark, unit)[0]
    best = score.max((1, 2))
    assert macro == np.mean([best[benchmark == b].mean() for b in ("a", "b")])


# The first stage commits to a branch on early utilities: a question that early utilities send
# down a branch keeps it even where late utilities would rather have the other branch's option.
def test_two_stage_commits_to_the_early_branch() -> None:
    score = np.array([[[0.0, 0.0], [1.0, 0.0]]])
    early = np.array([[[1.0, 0.0], [0.0, 0.0]]])
    cost = np.ones((1, 2, 2))
    points = sweep_two_stage(early, score, cost, cost, score, np.array(["a"]), (1.0, 1.0))
    assert points[0][1:] == (0.0, [1.0, 0.0, 0.0, 0.0])
    points = sweep_two_stage(score, score, cost, cost, score, np.array(["a"]), (1.0, 1.0))
    assert points[0][1:] == (1.0, [0.0, 0.0, 1.0, 0.0])
