"""Primary analysis: is re-splitting or re-checking the better use of an equal budget?"""

from dataclasses import dataclass, replace
from math import exp, sqrt
from statistics import NormalDist

import numpy as np

MAX_MISSING = 0.05
MIN_GROUPS = 10
BUDGET = 2
MARGIN = 0.9  # a variance ratio of 0.9 is about 5% less standard error
MARGINS = (0.95, MARGIN, 0.85)  # the others are reported for sensitivity
# Role, splitting method, cost unit and budget. The first is the primary analysis.
ANALYSES = (
    ("primary", "small", "tokens", BUDGET),
    ("secondary", "small", "seconds", BUDGET),
    ("secondary", "small", "tokens", 3),
    ("secondary", "self_contained", "tokens", BUDGET),
)


@dataclass(frozen=True)
class PrimaryResult:
    """ratio is re-split variance over re-check variance. Below 1 favours re-splitting."""

    ratio: float
    low: float
    high: float
    split_noise: float
    check_noise: float
    cost_ratio: float
    checks: float  # average checks per question when re-checking
    ratio_continuous: float  # if a fraction of a check could be bought, for reference
    questions: int
    dropped: int

    @property
    def direction(self) -> str:
        """Which option has less noise, however small the difference."""
        if self.high < 1:
            return "re-split"
        return "re-check" if self.low > 1 else "unresolved"

    def size(self, margin: float = MARGIN) -> str:
        """Whether the difference matters in practice: similar, meaningful or unresolved."""
        if not 0 < margin < 1:
            raise ValueError("margin must be between 0 and 1")
        if margin < self.low and self.high < 1 / margin:
            return "similar"
        return "meaningful" if self.high < margin or self.low > 1 / margin else "unresolved"


def noise_ratio(split, check, cost_ratio, budget: int = BUDGET, *, continuous: bool = False):
    """Re-split variance over re-check variance once every question is used.

    budget counts full passes of one split plus one check, so re-splitting buys that many
    splits. cost_ratio is the cost of a split over the cost of a checking pass. Re-checking
    spends the same on average. When that is not a whole number of checks, questions are
    randomly given the number below or above it, the same for both systems.
    """
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 2:
        raise ValueError("budget must be a whole number of at least two passes")
    checks = budget + (budget - 1) * np.asarray(cost_ratio, float)
    below = np.floor(checks)
    extra = checks - below
    share = 1 / checks if continuous else (1 - extra) / below + extra / (below + 1)
    return (split + check) / budget / (split + check * share)


def _t_quantile(df: int) -> float:
    """97.5% point of Student's t, by series expansion. Accurate to 0.001 from 9 df."""
    z = NormalDist().inv_cdf(0.975)
    first = (z**3 + z) / 4
    second = (5 * z**5 + 16 * z**3 + 3 * z) / 96
    third = (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384
    return z + first / df + second / df**2 + third / df**3


def analyze(
    mean: np.ndarray,
    check_var: np.ndarray,
    split_cost: np.ndarray,
    check_cost: np.ndarray,
    *,
    groups: np.ndarray | None = None,
    budget: int = BUDGET,
) -> PrimaryResult:
    """Compare both options from arrays shaped (question, system, split).

    mean and check_var come from components.score_moments. Costs are what each split and
    each checking pass used, including retries and fallbacks. NaN marks a missing score.
    A question with any missing value is dropped for every system. groups gives
    near-duplicate questions the same label so that they count as one.

    The 95% interval is a leave-one-group-out jackknife on the log ratio. In simulation it
    covered better than a percentile bootstrap, see scripts/simulate_primary.py.
    """
    data = [np.asarray(a, float) for a in (mean, check_var, split_cost, check_cost)]
    m = data[0]
    if m.ndim != 3 or not m.size or m.shape[2] < 2 or any(a.shape != m.shape for a in data):
        raise ValueError("need matching (question, system, split) arrays with two splits")
    if any(np.any(np.isinf(a)) for a in data):
        raise ValueError("values must be finite, or NaN when missing")
    labels = np.arange(len(m)) if groups is None else np.asarray(groups)
    if labels.shape != (len(m),):
        raise ValueError("need one group label per question")

    keep = ~np.any([np.isnan(a).any(axis=(1, 2)) for a in data], axis=0)
    dropped = int((~keep).sum())
    if dropped > MAX_MISSING * len(m):
        raise ValueError(f"{dropped} of {len(m)} questions are incomplete, over the 5% limit")
    m, v, b, c = (a[keep] for a in data)
    if np.any((m < 0) | (m > 1) | (v < 0) | (v > m * (1 - m) + 1e-12)):
        raise ValueError("impossible mean or checking variance for a score in [0, 1]")
    if np.any(b < 0) or np.any(c <= 0):
        raise ValueError("split costs cannot be negative and check costs must be positive")

    # Averaging over all system pairs equals averaging over systems, up to a factor of two
    # that cancels in every ratio below. Question counts cancel too, so group sums suffice.
    per_question = np.stack(
        [m.var(axis=2, ddof=1).mean(1), v.mean((1, 2)), b.mean((1, 2)), c.mean((1, 2))], axis=1
    )
    _, index = np.unique(labels[keep], return_inverse=True)
    sums = np.zeros((index.max() + 1, 4))
    np.add.at(sums, index, per_question)
    n = len(sums)
    if n < MIN_GROUPS:
        raise ValueError(f"need at least {MIN_GROUPS} independent groups of questions")

    split, check, split_price, check_price = 2 * per_question.mean(0)
    if split + check == 0:
        raise ValueError("no noise from either step, so the ratio is undefined")
    price = split_price / check_price
    checks = budget + (budget - 1) * price

    d, v, b, c = (sums.sum(0) - sums).T
    if np.any(d + v <= 0):
        raise ValueError("all noise comes from one group, so the interval is undefined")
    left_out = np.log(noise_ratio(d, v, b / c, budget))
    error = sqrt((n - 1) / n * float(((left_out - left_out.mean()) ** 2).sum()))
    ratio = float(noise_ratio(split, check, price, budget))
    margin = exp(_t_quantile(n - 1) * error)
    return PrimaryResult(
        ratio=ratio,
        low=ratio / margin,
        high=ratio * margin,
        split_noise=float(split),
        check_noise=float(check),
        cost_ratio=float(price),
        checks=float(checks),
        ratio_continuous=float(noise_ratio(split, check, price, budget, continuous=True)),
        questions=int(keep.sum()),
        dropped=dropped,
    )


def stress_missing(mean, check_var, split_cost, check_cost, *, budget: int = BUDGET):
    """Widen the interval to allow for missing questions. Any conclusion stays provisional.

    Fills every missing question with a copy of one observed question, trying each in turn,
    and keeps the lowest and highest interval ends seen. This assumes that missing questions
    are no more extreme than the most extreme one observed.
    """
    data = [np.asarray(a, float) for a in (mean, check_var, split_cost, check_cost)]
    result = analyze(*data, budget=budget)
    if not result.dropped:
        return result
    gone = np.any([np.isnan(a).any(axis=(1, 2)) for a in data], axis=0)
    low, high = result.low, result.high
    for stand_in in np.flatnonzero(~gone):
        source = np.where(gone, stand_in, np.arange(len(gone)))
        filled = analyze(*(a[source] for a in data), budget=budget)
        low, high = min(low, filled.low), max(high, filled.high)
    return replace(result, low=low, high=high)
