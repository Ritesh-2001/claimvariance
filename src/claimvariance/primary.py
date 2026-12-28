"""Primary analysis: is re-splitting or re-checking the better use of an equal budget?"""

from dataclasses import dataclass
from math import ceil, exp, floor, sqrt
from statistics import NormalDist

import numpy as np

MAX_MISSING = 0.05
MIN_GROUPS = 10
SIMILAR = 0.9  # an interval inside 0.9 to 1/0.9 counts as no meaningful difference


@dataclass(frozen=True)
class PrimaryResult:
    """ratio is re-split noise over re-check noise. Below 1 favours re-splitting."""

    ratio: float
    low: float
    high: float
    split_noise: float
    check_noise: float
    cost_ratio: float
    checks: float
    ratio_fewer_checks: float
    ratio_more_checks: float
    questions: int
    dropped: int

    @property
    def verdict(self) -> str:
        if self.high < 1:
            return "re-split"
        if self.low > 1:
            return "re-check"
        return "similar" if self.low > SIMILAR and self.high < 1 / SIMILAR else "unresolved"


def noise_ratio(split, check, cost_ratio, budget: int = 2, checks=None):
    """Re-split noise over re-check noise once every question is used.

    budget counts full passes of one split plus one check, so re-splitting buys that many
    splits. cost_ratio is the cost of a split over the cost of a checking pass. By default
    re-checking spends exactly the same amount, which may be a fractional number of checks.
    """
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 2:
        raise ValueError("budget must be a whole number of at least two passes")
    if checks is None:
        checks = budget + (budget - 1) * np.asarray(cost_ratio, float)
    return (split + check) / budget / (split + check / checks)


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
    budget: int = 2,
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
        ratio_fewer_checks=float(noise_ratio(split, check, price, budget, floor(checks))),
        ratio_more_checks=float(noise_ratio(split, check, price, budget, ceil(checks))),
        questions=int(keep.sum()),
        dropped=dropped,
    )
