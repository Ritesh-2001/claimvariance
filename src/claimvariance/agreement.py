"""Compare evaluator scores with human judgements.

Works on plain arrays and never opens the label file. "Bad" means a person marked the
sentence as unsupported, and "flagged" means the evaluator failed it.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import erf, sqrt

import numpy as np

from .primary import MIN_GROUPS, _t_quantile, noise_ratio


@dataclass(frozen=True)
class Interval:
    value: float
    low: float
    high: float

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0


def _interval(value: float, left_out: np.ndarray) -> Interval:
    """95% leave-one-question-out jackknife."""
    n = len(left_out)
    if n < MIN_GROUPS:
        raise ValueError(f"need at least {MIN_GROUPS} questions")
    if not np.isfinite(value) or not np.all(np.isfinite(left_out)):
        raise ValueError("undefined when one question is left out")
    spread = float(((left_out - left_out.mean()) ** 2).sum())
    margin = _t_quantile(n - 1) * sqrt((n - 1) / n * spread)
    return Interval(float(value), float(value - margin), float(value + margin))


def _sentences(support, bad, question):
    support, bad, question = np.asarray(support, float), np.asarray(bad), np.asarray(question)
    if support.ndim != 2 or not support.size or bad.dtype != bool:
        raise ValueError("need support shaped (sentence, split) and true or false labels")
    if bad.shape != question.shape or bad.shape != support.shape[:1]:
        raise ValueError("need one label and one question number per sentence")
    if not np.all((support >= 0) & (support <= 1)):
        raise ValueError("support must be a probability, with no missing scores")
    return support, bad, question


def confusion(support, bad, question) -> np.ndarray:
    """Expected counts for one random run, shaped (question, 4).

    Columns are bad and flagged, bad and passed, good and flagged, good and passed. A
    sentence is flagged with probability 1 - support, averaged over splits.
    """
    support, bad, question = _sentences(support, bad, question)
    flagged = 1 - support.mean(axis=1)
    columns = (bad * flagged, bad * (1 - flagged), ~bad * flagged, ~bad * (1 - flagged))
    return np.stack([np.bincount(question, column) for column in columns], axis=1)


def precision(c):
    return c[..., 0] / (c[..., 0] + c[..., 2])


def recall(c):
    return c[..., 0] / (c[..., 0] + c[..., 1])


def f1(c):
    return 2 * c[..., 0] / (2 * c[..., 0] + c[..., 1] + c[..., 2])


def balanced_accuracy(c):
    """Average of the share of bad sentences flagged and good ones passed. Chance is 0.5."""
    return (recall(c) + c[..., 3] / (c[..., 2] + c[..., 3])) / 2


METRICS = {
    "balanced accuracy": balanced_accuracy,
    "precision": precision,
    "recall": recall,
    "F1": f1,
}


def estimate(metric: Callable, counts: np.ndarray) -> Interval:
    total = counts.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return _interval(metric(total), metric(total - counts))


def difference(metric: Callable, first: np.ndarray, second: np.ndarray) -> Interval:
    """First minus second, paired by question. Both must describe the same sentences."""
    if first.shape != second.shape or not np.allclose(
        first[:, [0, 2]] + first[:, [1, 3]], second[:, [0, 2]] + second[:, [1, 3]]
    ):
        raise ValueError("both methods must cover the same sentences and labels")
    a, b = first.sum(0), second.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return _interval(metric(a) - metric(b), metric(a - first) - metric(b - second))


def _auc(score: np.ndarray, bad: np.ndarray) -> float:
    _, place, count = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[place]
    good, ill = int((~bad).sum()), int(bad.sum())
    if not good or not ill:
        return float("nan")
    return float((rank[~bad].sum() - good * (good + 1) / 2) / (good * ill))


def ranking(support, bad, question) -> Interval:
    """Chance that a random good sentence has more support than a random bad one.

    Averaged over splits. Unlike the other measures it ignores how strict a method is.
    """
    support, bad, question = _sentences(support, bad, question)

    def area(keep):
        return float(np.mean([_auc(s[keep], bad[keep]) for s in support.T]))

    left_out = [area(question != q) for q in np.unique(question)]
    return _interval(area(np.ones(len(bad), bool)), np.array(left_out))


@dataclass(frozen=True)
class Pair:
    """One pair of systems. Gaps are first minus second, in share of sentences supported."""

    first: int
    second: int
    human: Interval
    error: Interval  # evaluator gap minus human gap, averaged over reruns
    evaluator: float
    bias_squared: float  # corrected for the few splits, so it can fall below zero
    rerun: dict[str, float]  # variance of the evaluator gap between reruns, by design

    def wrong_winner(self, design: str) -> float:
        """Chance that one rerun prefers the system people do not. Assumes normal noise."""
        if self.human.value == 0:
            return float("nan")
        lead = self.evaluator if self.human.value > 0 else -self.evaluator
        if self.rerun[design] == 0:
            return 0.5 if lead == 0 else float(lead < 0)
        return (1 - erf(lead / sqrt(2 * self.rerun[design]))) / 2


def system_gaps(mean, check_var, human, cost_ratios: dict[str, float]) -> list[Pair]:
    """Compare every pair of systems on the fixed set of questions.

    mean and check_var are shaped (question, system, split) and human (question, system).
    With more than one split, cost_ratios names the prices at which to compare two passes
    of re-splitting with re-checking.
    """
    m, v, h = (np.asarray(a, float) for a in (mean, check_var, human))
    if m.ndim != 3 or v.shape != m.shape or h.shape != m.shape[:2] or m.shape[1] < 2:
        raise ValueError("need matching (question, system, split) scores and human scores")
    if any(not np.all((a >= 0) & (a <= 1)) for a in (m, v, h)):
        raise ValueError("scores must lie in [0, 1], with none missing")
    n, systems, splits = m.shape
    split_var = m.var(axis=2, ddof=1) if splits > 1 else np.zeros_like(h)
    score, check = m.mean(2), v.mean(2)

    def paired(x):
        return _interval(x.mean(), (x.sum() - x) / (n - 1))

    pairs = []
    for i in range(systems):
        for j in range(i + 1, systems):
            d = float(split_var[:, [i, j]].sum(1).mean())
            c = float(check[:, [i, j]].sum(1).mean())
            rerun = {"one pass": (d + c) / n}
            if splits > 1 and d + c > 0:
                rerun["re-split"] = (d + c) / 2 / n
                for name, price in cost_ratios.items():
                    ratio = float(noise_ratio(d, c, price))
                    rerun[f"re-check, {name}"] = rerun["re-split"] / ratio
            gap, truth = score[:, i] - score[:, j], h[:, i] - h[:, j]
            error = paired(gap - truth)
            bias_squared = error.value**2 - d / splits / n
            pairs.append(
                Pair(i, j, paired(truth), error, float(gap.mean()), bias_squared, rerun)
            )
    return pairs
