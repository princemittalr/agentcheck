"""Compare a baseline and a candidate eval log: regression, improvement or inconclusive.

Primary test (decides the verdict):
- one epoch per sample in both logs: exact McNemar on the paired pass/fail table;
- the same number of epochs on both sides for every sample: paired sign-flip permutation
  test on per-sample differences (exact under exchangeability, so A/A false alarms stay
  <= alpha);
- different epoch counts (e.g. a 5-epoch baseline against a 1-epoch candidate): stratified
  permutation test that re-splits each sample's pooled epochs between the two sides,
  because a difference of means over unequal epoch counts is not symmetric and sign
  flipping loses its guarantee.
The interval comes from the paired cluster bootstrap. Samples are the unit; epochs are
never resampled alone.
Per-category tests use the same method and are adjusted with Benjamini-Hochberg; they
explain where a change happened but do not change the verdict.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from inspect_ai.log import EvalLog

from agentcheck.stats.bootstrap import paired_bootstrap, per_sample_differences
from agentcheck.stats.mcnemar import exact_mcnemar_p, paired_counts
from agentcheck.stats.multiple import bh_adjust
from agentcheck.stats.permutation import sign_flip_p, stratified_permutation_p
from agentcheck.stats.sequential import look_alphas
from agentcheck.summary import SampleRecord, per_sample


class Verdict(StrEnum):
    REGRESSION = "regression"
    IMPROVEMENT = "improvement"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class TestResult:
    method: str  # "mcnemar", "permutation" or "stratified permutation"
    n_samples: int
    baseline_rate: float
    candidate_rate: float
    difference: float  # candidate minus baseline
    low: float
    high: float
    p_value: float


@dataclass(frozen=True)
class CategoryResult:
    category: str
    test: TestResult
    p_adjusted: float
    flagged: bool


@dataclass(frozen=True)
class Comparison:
    verdict: Verdict
    overall: TestResult
    categories: list[CategoryResult]
    alpha: float


def primary_test(
    base: Mapping[str, Sequence[bool]],
    cand: Mapping[str, Sequence[bool]],
    *,
    n_resamples: int,
    seed: int,
) -> tuple[str, float, float]:
    """The test that decides the verdict: (method, p-value, sum of per-sample differences).

    Both sides must cover the same samples (checked).
    """
    diffs = per_sample_differences(base, cand)  # also checks that the samples match
    if all(len(v) == 1 for v in (*base.values(), *cand.values())):
        counts = paired_counts(
            {k: v[0] for k, v in base.items()}, {k: v[0] for k, v in cand.items()}
        )
        p = exact_mcnemar_p(counts.baseline_only, counts.candidate_only)
        return "mcnemar", p, sum(diffs)
    if all(len(base[k]) == len(cand[k]) for k in base):
        return "permutation", sign_flip_p(diffs, n_resamples=n_resamples, seed=seed), sum(diffs)
    keys = sorted(base)
    p = stratified_permutation_p(
        [base[k] for k in keys], [cand[k] for k in keys], n_resamples=n_resamples, seed=seed
    )
    return "stratified permutation", p, sum(diffs)


def _rate(records: Mapping[str, SampleRecord]) -> float:
    """Mean over samples of each sample's pass rate (each sample weighs the same)."""
    return sum(sum(r.passes) / len(r.passes) for r in records.values()) / len(records)


def _test(
    base: Mapping[str, SampleRecord],
    cand: Mapping[str, SampleRecord],
    alpha: float,
    n_resamples: int,
    seed: int,
) -> TestResult:
    base_passes = {k: r.passes for k, r in base.items()}
    cand_passes = {k: r.passes for k, r in cand.items()}
    boot = paired_bootstrap(
        base_passes, cand_passes, n_resamples=n_resamples, confidence=1 - alpha, seed=seed
    )
    method, p, _ = primary_test(base_passes, cand_passes, n_resamples=n_resamples, seed=seed)
    return TestResult(
        method=method,
        n_samples=boot.n_samples,
        baseline_rate=_rate(base),
        candidate_rate=_rate(cand),
        difference=boot.difference,
        low=boot.low,
        high=boot.high,
        p_value=p,
    )


def decide(
    base: Mapping[str, Sequence[bool]],
    cand: Mapping[str, Sequence[bool]],
    *,
    alpha: float = 0.05,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> Verdict:
    """The primary test only, without the report: same verdict as compare_records, faster."""
    _, p, diff = primary_test(base, cand, n_resamples=n_resamples, seed=seed)
    if p >= alpha:
        return Verdict.INCONCLUSIVE
    return Verdict.REGRESSION if diff < 0 else Verdict.IMPROVEMENT


def sequential_decide(
    base: Mapping[str, Sequence[bool]],
    cand: Mapping[str, Sequence[bool]],
    *,
    looks: int,
    alpha: float = 0.05,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> tuple[Verdict, int]:
    """Look after each of `looks` equal batches of epochs; stop at the first verdict.

    Returns the verdict and the epochs per sample used. Each look tests at its share of
    alpha (O'Brien-Fleming-type spending), so false alarms stay <= alpha overall.
    """
    epochs = min(len(v) for v in (*base.values(), *cand.values()))
    if epochs % looks:
        raise ValueError(f"{epochs} epochs cannot be split into {looks} equal looks")
    batch = epochs // looks
    for k, look_alpha in enumerate(look_alphas(looks, alpha), start=1):
        used = k * batch
        verdict = decide(
            {s: v[:used] for s, v in base.items()},
            {s: v[:used] for s, v in cand.items()},
            alpha=look_alpha,
            n_resamples=n_resamples,
            seed=seed,
        )
        if verdict is not Verdict.INCONCLUSIVE:
            return verdict, used
    return Verdict.INCONCLUSIVE, epochs


def compare_records(
    base: Mapping[str, SampleRecord],
    cand: Mapping[str, SampleRecord],
    *,
    alpha: float = 0.05,
    fdr: float = 0.05,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> Comparison:
    if base.keys() != cand.keys():
        missing = sorted(base.keys() ^ cand.keys())
        raise ValueError(f"logs cover different samples; not in both: {missing[:5]}")
    overall = _test(base, cand, alpha, n_resamples, seed)
    if overall.p_value < alpha:
        verdict = Verdict.REGRESSION if overall.difference < 0 else Verdict.IMPROVEMENT
    else:
        verdict = Verdict.INCONCLUSIVE

    by_cat: dict[str, list[str]] = defaultdict(list)
    for key, rec in base.items():
        by_cat[rec.category].append(key)
    cats = sorted(by_cat)
    tests = [
        _test(
            {k: base[k] for k in by_cat[c]},
            {k: cand[k] for k in by_cat[c]},
            alpha,
            n_resamples,
            seed,
        )
        for c in cats
    ]
    adjusted = bh_adjust([t.p_value for t in tests])
    categories = [
        CategoryResult(c, t, q, q <= fdr) for c, t, q in zip(cats, tests, adjusted, strict=True)
    ]
    return Comparison(verdict, overall, categories, alpha)


def merged_records(logs: Sequence[EvalLog]) -> dict[str, SampleRecord]:
    """Per-sample records with the epochs of several logs of one agent concatenated."""
    if not logs:
        raise ValueError("no logs")
    merged = per_sample(logs[0])
    for log in logs[1:]:
        more = per_sample(log)
        if more.keys() != merged.keys():
            raise ValueError(f"{log.location} covers different samples from {logs[0].location}")
        for k, rec in more.items():
            merged[k].passes.extend(rec.passes)
            merged[k].output_errors += rec.output_errors
    return merged


def compare_logs(
    baseline: EvalLog | Sequence[EvalLog],
    candidate: EvalLog | Sequence[EvalLog],
    *,
    alpha: float = 0.05,
    fdr: float = 0.05,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> Comparison:
    """Compare two agents; each side may be several logs, whose epochs are pooled."""
    bases = [baseline] if isinstance(baseline, EvalLog) else list(baseline)
    cands = [candidate] if isinstance(candidate, EvalLog) else list(candidate)
    tasks = {log.eval.task for log in (*bases, *cands)}
    if len(tasks) != 1:
        raise ValueError(f"different tasks: {sorted(tasks)}")
    return compare_records(
        merged_records(bases),
        merged_records(cands),
        alpha=alpha,
        fdr=fdr,
        n_resamples=n_resamples,
        seed=seed,
    )


def render(c: Comparison, baseline: EvalLog, candidate: EvalLog) -> str:
    o = c.overall
    conf = f"{(1 - c.alpha) * 100:.4g}"
    lines = [
        f"Baseline:  {baseline.eval.model}  ({baseline.location})",
        f"Candidate: {candidate.eval.model}  ({candidate.location})",
        "",
        f"VERDICT: {c.verdict.value.upper()}",
        f"  pass rate {o.baseline_rate:.3f} -> {o.candidate_rate:.3f}"
        f"  (difference {o.difference:+.3f}, {conf}% CI [{o.low:+.3f}, {o.high:+.3f}])",
        f"  {o.method}, {o.n_samples} samples, p = {o.p_value:.4g}, alpha = {c.alpha}",
        "",
        f"{'category':<10} {'base':>6} {'cand':>6} {'diff':>7} {'p':>8} {'p(BH)':>8}",
    ]
    for cr in c.categories:
        t = cr.test
        flag = "  <-" if cr.flagged else ""
        lines.append(
            f"{cr.category:<10} {t.baseline_rate:>6.3f} {t.candidate_rate:>6.3f} "
            f"{t.difference:>+7.3f} {t.p_value:>8.4f} {cr.p_adjusted:>8.4f}{flag}"
        )
    if c.verdict is Verdict.INCONCLUSIVE:
        lines += ["", "Inconclusive: no significant difference at this sample size."]
    return "\n".join(lines)
