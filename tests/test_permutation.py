"""Spec for the sign-flip permutation test."""

import random
from itertools import product
from math import comb

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy.stats import permutation_test

from agentcheck.stats.mcnemar import exact_mcnemar_p
from agentcheck.stats.permutation import sign_flip_p, stratified_permutation_p

fractions = st.sampled_from([-1.0, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 1.0])


def test_hand_checked() -> None:
    # 3 non-zero, all positive: only ++ + and --- reach |sum| = 3 -> 2 / 8
    assert sign_flip_p([1.0, 1.0, 1.0, 0.0]) == pytest.approx(2 / 8)
    assert sign_flip_p([0.0, 0.0]) == 1.0
    assert sign_flip_p([0.5, -0.5]) == 1.0


@given(st.integers(0, 8), st.integers(0, 8))
def test_equals_exact_mcnemar_for_single_epoch(b: int, c: int) -> None:
    """With differences in {-1, 0, +1}, sign flipping is the exact McNemar test.

    (Up to 16 discordant pairs, where both are exact.)
    """
    diffs = [-1.0] * b + [1.0] * c + [0.0] * 5
    assert sign_flip_p(diffs) == pytest.approx(exact_mcnemar_p(b, c), rel=1e-12)


@settings(max_examples=40, deadline=None)
@given(st.lists(fractions, min_size=2, max_size=12))
def test_matches_scipy_exact(diffs: list[float]) -> None:
    if abs(sum(diffs)) < 1e-9:
        # Observed mean is exactly 0 in real arithmetic, so p = 1. SciPy can return less
        # here because it compares against a float residue such as 5e-17.
        assert sign_flip_p(diffs) == 1.0
        return
    x = np.array(diffs)
    ref = permutation_test(
        (x, np.zeros_like(x)),
        lambda a, b: np.mean(a - b),
        permutation_type="samples",
        alternative="two-sided",
        n_resamples=np.inf,
    ).pvalue
    assert sign_flip_p(diffs) == pytest.approx(ref, abs=1e-9)


def test_monte_carlo_is_close_to_exact() -> None:
    rng = random.Random(0)
    diffs = [rng.choice([-0.4, -0.2, 0.2, 0.4, 0.6]) for _ in range(16)]
    exact = sign_flip_p(diffs)
    assert sign_flip_p([*diffs, 0.0, 0.0]) == exact  # zeros never count: still exact
    # 32 non-zero (two copies) takes the Monte Carlo path; compare with SciPy's own MC
    doubled = [*diffs, *diffs]
    x = np.array(doubled)
    ref = permutation_test(
        (x, np.zeros_like(x)),
        lambda a, b: np.mean(a - b),
        permutation_type="samples",
        n_resamples=100_000,
        rng=0,
    ).pvalue
    assert sign_flip_p(doubled, n_resamples=100_000) == pytest.approx(ref, abs=0.005)


def test_monte_carlo_never_returns_zero() -> None:
    assert sign_flip_p([1.0] * 40, n_resamples=1000) == pytest.approx(1 / 1001)


def test_aa_false_alarms_at_most_alpha() -> None:
    """Exchangeable runs: the rejection rate must not exceed 5% (by construction)."""
    rng = random.Random(1)
    rejections = 0
    reps = 400
    for _ in range(reps):
        ps = [rng.betavariate(3, 1) for _ in range(60)]
        diffs = [
            sum(rng.random() < p for _ in range(5)) / 5
            - sum(rng.random() < p for _ in range(5)) / 5
            for p in ps
        ]
        rejections += sign_flip_p(diffs, n_resamples=1000, seed=rng.randrange(2**31)) < 0.05
    assert rejections / reps <= 0.05 + 2 * (0.05 * 0.95 / reps) ** 0.5


@pytest.mark.parametrize(("diffs", "n"), [([], 100), ([1.0], 0)])
def test_bad_input_is_refused(diffs: list[float], n: int) -> None:
    with pytest.raises(ValueError, match=r"no differences|n_resamples"):
        sign_flip_p(diffs, n_resamples=n)


# --- stratified permutation (unequal epochs) -----------------------------------------


def _exact_stratified_p(base: list[list[bool]], cand: list[list[bool]]) -> float:
    """Reference: enumerate every re-split of every sample with its hypergeometric weight."""
    observed = abs(sum(sum(c) / len(c) - sum(b) / len(b) for b, c in zip(base, cand, strict=True)))
    supports = []
    for b, c in zip(base, cand, strict=True):
        k, nb, nc = sum(b) + sum(c), len(b), len(c)
        total = comb(nb + nc, nc)
        supports.append(
            [
                (h / nc - (k - h) / nb, comb(k, h) * comb(nb + nc - k, nc - h) / total)
                for h in range(max(0, k - nb), min(k, nc) + 1)
            ]
        )
    p = 0.0
    for combo in product(*supports):
        if abs(sum(d for d, _ in combo)) >= observed - 1e-12:
            weight = 1.0
            for _, w in combo:
                weight *= w
            p += weight
    return p


def test_stratified_hand_checked() -> None:
    # One sample, baseline 1 epoch (fail), candidate 3 epochs (all pass): k = 3 of 4.
    # Re-splits: the baseline's single epoch is the fail with prob 1/4 (observed, T = +1)
    # or a pass with prob 3/4 (T = 2/3 - 1 = -1/3). Two-sided: P(|T| >= 1) = 1/4.
    p = stratified_permutation_p([[False]], [[True, True, True]], n_resamples=20_000, seed=1)
    assert p == pytest.approx(0.25, abs=0.01)
    assert stratified_permutation_p([[True]], [[True, True]]) == 1.0  # nothing can move
    assert stratified_permutation_p([[False, False]], [[False]]) == 1.0


@example(  # exact p summed to 1.0000000000000002 (found by Hypothesis)
    pairs=[
        ([True, True, True], [False, True]),
        ([False], [False, True]),
        ([True], [False, True, True]),
    ]
)
@settings(max_examples=25, deadline=None)
@given(
    st.lists(
        st.tuples(
            st.lists(st.booleans(), min_size=1, max_size=3),
            st.lists(st.booleans(), min_size=1, max_size=4),
        ),
        min_size=1,
        max_size=4,
    )
)
def test_stratified_matches_exact_enumeration(pairs: list[tuple[list[bool], list[bool]]]) -> None:
    base = [b for b, _ in pairs]
    cand = [c for _, c in pairs]
    # Summed float weights can land an ulp above 1 (found by Hypothesis).
    exact = min(1.0, _exact_stratified_p(base, cand))
    n = 20_000
    mc = stratified_permutation_p(base, cand, n_resamples=n, seed=7)
    # Monte Carlo error plus the +1 correction: well within 5 standard errors
    se = max((exact * (1 - exact) / n) ** 0.5, 1 / n)
    assert abs(mc - exact) <= 5 * se + 1 / (n + 1)


def test_stratified_aa_false_alarms_stay_at_alpha_with_unequal_epochs() -> None:
    """The case sign flipping does not cover: 2 baseline epochs vs 5 candidate epochs."""
    rng = random.Random(3)
    probs = [rng.betavariate(2.4, 1.6) for _ in range(40)]  # mean 0.6, spread 4
    reps, alarms = 300, 0
    for rep in range(reps):
        base = [[rng.random() < p for _ in range(2)] for p in probs]
        cand = [[rng.random() < p for _ in range(5)] for p in probs]
        alarms += stratified_permutation_p(base, cand, n_resamples=500, seed=rep) < 0.05
    # Exact test: expected rate <= 0.05; 30/300 would be far outside (binomial upper tail)
    assert alarms <= 25


def test_stratified_detects_a_clear_drop() -> None:
    base = [[True] * 3 for _ in range(30)]
    cand = [[True] if i >= 10 else [False] for i in range(30)]
    assert stratified_permutation_p(base, cand, seed=0) < 0.001


def test_stratified_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="same non-zero"):
        stratified_permutation_p([], [])
    with pytest.raises(ValueError, match="same non-zero"):
        stratified_permutation_p([[True]], [[True], [False]])
    with pytest.raises(ValueError, match="at least one epoch"):
        stratified_permutation_p([[]], [[True]])
    with pytest.raises(ValueError, match="n_resamples"):
        stratified_permutation_p([[True]], [[False]], n_resamples=0)
