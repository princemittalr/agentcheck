"""Paired sign-flip permutation test on per-sample differences.

Under the null that baseline and candidate are exchangeable (an A/A comparison), each
sample's difference d_i = candidate rate - baseline rate is as likely to be +d_i as
-d_i. Flipping signs at random gives the exact null distribution of the mean, so the
false-alarm rate is at most alpha by construction, whatever n is. That is the guarantee
the percentile bootstrap lacks at n = 60.
"""

import itertools
from collections.abc import Sequence
from functools import cache

import numpy as np
import numpy.typing as npt

EXACT_MAX_NONZERO = 16  # 2**16 = 65,536 sign patterns: exact enumeration stays fast
_TOL = 1e-12


@cache
def _all_signs(k: int) -> npt.NDArray[np.int8]:
    return np.array(list(itertools.product((1, -1), repeat=k)), dtype=np.int8)


def sign_flip_p(diffs: Sequence[float], n_resamples: int = 10_000, seed: int = 0) -> float:
    """Two-sided p-value for mean(diffs) == 0.

    Exact when at most EXACT_MAX_NONZERO differences are non-zero (zeros never change
    the statistic). Otherwise Monte Carlo with the +1 correction (Phipson & Smyth 2010),
    which keeps the p-value valid. NumPy vectorises the sign matrix; it is a runtime
    dependency of Inspect already.
    """
    if not diffs:
        raise ValueError("no differences")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    nonzero = np.array([d for d in diffs if d != 0.0], dtype=np.float64)
    if nonzero.size == 0:
        return 1.0
    observed = abs(float(nonzero.sum()))
    if nonzero.size <= EXACT_MAX_NONZERO:
        totals = _all_signs(nonzero.size) @ nonzero
        return float(np.count_nonzero(np.abs(totals) >= observed - _TOL)) / totals.size
    rng = np.random.default_rng(seed)
    signs = rng.integers(0, 2, size=(n_resamples, nonzero.size), dtype=np.int8) * 2 - 1
    extreme = int(np.count_nonzero(np.abs(signs @ nonzero) >= observed - _TOL))
    return (extreme + 1) / (n_resamples + 1)


def stratified_permutation_p(
    baseline: Sequence[Sequence[bool]],
    candidate: Sequence[Sequence[bool]],
    n_resamples: int = 10_000,
    seed: int = 0,
) -> float:
    """Two-sided p-value for sum_i (candidate rate_i - baseline rate_i) == 0.

    For runs whose epoch counts differ between the two sides. Sign flipping assumes each
    per-sample difference is symmetric about 0 under the null, which holds only when both
    sides have the same number of epochs (a mean of 1 epoch minus a mean of 5 is skewed).
    Here the null is that, within each sample, all epochs are exchangeable between the
    two sides, whatever their counts: the pooled outcomes of sample i are re-split at
    random into groups of the original sizes. With pass/fail outcomes that re-split is
    one hypergeometric draw per sample. Samples are the strata; nothing moves between
    samples. Monte Carlo with the +1 correction (Phipson & Smyth 2010), so the p-value is
    valid for any n_resamples.

    Args:
        baseline: per sample, the baseline's epoch outcomes.
        candidate: per sample (same order), the candidate's epoch outcomes.
    """
    if not baseline or len(baseline) != len(candidate):
        raise ValueError("need the same non-zero number of samples on both sides")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    n_b = np.array([len(v) for v in baseline], dtype=np.int64)
    n_c = np.array([len(v) for v in candidate], dtype=np.int64)
    if (n_b == 0).any() or (n_c == 0).any():
        raise ValueError("every sample needs at least one epoch on each side")
    k_b = np.array([sum(v) for v in baseline], dtype=np.int64)
    k_c = np.array([sum(v) for v in candidate], dtype=np.int64)
    k = k_b + k_c
    observed = abs(float(np.sum(k_c / n_c - k_b / n_b)))
    # An all-pass or all-fail sample contributes 0 to every re-split (and to the observed
    # statistic), so only mixed samples are simulated.
    informative = (k > 0) & (k < n_b + n_c)
    if not informative.any():
        return 1.0
    k, n_b, n_c = k[informative], n_b[informative], n_c[informative]
    rng = np.random.default_rng(seed)
    # H[r, i]: candidate passes in sample i after re-split r ~ Hypergeom(k_i, n_i - k_i, n_c_i)
    h = rng.hypergeometric(k, n_b + n_c - k, n_c, size=(n_resamples, k.size))
    totals = np.sum(h / n_c - (k - h) / n_b, axis=1)
    extreme = int(np.count_nonzero(np.abs(totals) >= observed - _TOL))
    return (extreme + 1) / (n_resamples + 1)
