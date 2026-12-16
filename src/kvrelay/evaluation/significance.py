# Paired statistical significance tests (exact McNemar for binary scores, permutation otherwise).

import numpy as np
from jaxtyping import Float
from scipy import stats


# Two-sided paired p-value comparing per-question scores across two arms.
def paired_pvalue(
    scores_a: Float[np.ndarray, " question"],
    scores_b: Float[np.ndarray, " question"],
    n_resamples: int = 10_000,
) -> float:
    if scores_a.shape != scores_b.shape:
        raise ValueError("paired scores must have the same shape")
    is_binary = bool(np.isin(scores_a, (0, 1)).all() and np.isin(scores_b, (0, 1)).all())
    if is_binary:
        only_a_correct = int(((scores_a == 1) & (scores_b == 0)).sum())
        only_b_correct = int(((scores_a == 0) & (scores_b == 1)).sum())
        return mcnemar_pvalue(only_a_correct, only_b_correct)
    return sign_flip_pvalue(scores_a - scores_b, n_resamples)


# Exact two-sided McNemar test on discordant binary pairs (H0: p = 0.5).
def mcnemar_pvalue(only_a_correct: int, only_b_correct: int) -> float:
    discordant = only_a_correct + only_b_correct
    if discordant == 0:
        return 1.0
    return float(stats.binomtest(only_a_correct, discordant).pvalue)


# Two-sided paired sign-flip randomization test for continuous score differences.
# For a 1-sample input, SciPy's `permutation_type="samples"` randomly flips signs, so rng=0 keeps
# reported p-values deterministic.
def sign_flip_pvalue(differences: Float[np.ndarray, " question"], n_resamples: int) -> float:
    test = stats.permutation_test(
        (differences,),
        np.mean,
        permutation_type="samples",
        n_resamples=n_resamples,
        vectorized=True,
        rng=0,
    )
    return float(test.pvalue)
