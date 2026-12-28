"""Variance components for nested runs: question > split > check."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Components:
    """Average per-answer variance from re-splitting and from re-checking."""

    split: float
    check: float

    @property
    def split_share(self) -> float:
        total = self.split + self.check
        return self.split / total if total > 0 else float("nan")


def score_moments(support: np.ndarray) -> tuple[float, float]:
    """Mean and re-check variance of one answer's score, for one split.

    support[i] is the probability that sentence i passes. A sentence passes when all its
    claims do, so with independent checks it is the product of the claim probabilities.
    """
    p = np.asarray(support, dtype=float)
    if p.ndim != 1 or p.size == 0 or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("support needs at least one probability in [0, 1]")
    return float(p.mean()), float((p * (1 - p)).sum() / p.size**2)


def from_probabilities(mean: np.ndarray, check_var: np.ndarray) -> Components:
    """Components from score_moments output. The last axis is splits."""
    mean, check_var = np.asarray(mean, float), np.asarray(check_var, float)
    if mean.ndim < 1 or not mean.size or mean.shape != check_var.shape or mean.shape[-1] < 2:
        raise ValueError("need matching arrays with at least two splits")
    if not np.all(
        (mean >= 0) & (mean <= 1) & (check_var >= 0) & (check_var <= mean * (1 - mean) + 1e-12)
    ):
        raise ValueError("impossible conditional moments for a score in [0,1]")
    return Components(float(mean.var(axis=-1, ddof=1).mean()), float(check_var.mean()))


def from_samples(scores: np.ndarray) -> Components:
    """Components from sampled scores with axes (..., split, check).

    The split estimate can be negative when splitting adds little. It is not truncated,
    because truncation would bias averages upward.
    """
    scores = np.asarray(scores, float)
    if not scores.size or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("scores must be finite and in [0,1]")
    if scores.ndim < 2 or min(scores.shape[-2:]) < 2:
        raise ValueError("need at least two splits and two checks")
    check = float(scores.var(axis=-1, ddof=1).mean())
    between = float(scores.mean(axis=-1).var(axis=-1, ddof=1).mean())
    return Components(between - check / scores.shape[-1], check)


def bootstrap_split_share(
    mean: np.ndarray, check_var: np.ndarray, rng: np.random.Generator, draws: int = 2000
) -> tuple[float, float]:
    """95% interval for the split share, resampling whole questions (axis 0)."""
    mean, check_var = np.asarray(mean, float), np.asarray(check_var, float)
    from_probabilities(mean, check_var)
    if mean.ndim < 2 or len(mean) < 2 or type(draws) is not int or draws < 2:
        raise ValueError("need two or more questions and bootstrap draws")
    n = mean.shape[0]
    split_q = mean.var(axis=-1, ddof=1).reshape(n, -1).mean(axis=1)
    check_q = check_var.reshape(n, -1).mean(axis=1)
    pick = rng.integers(n, size=(draws, n))
    split, check = split_q[pick].mean(axis=1), check_q[pick].mean(axis=1)
    if np.any(split + check == 0):
        raise ValueError("undefined split share in zero-variance bootstrap replicate")
    low, high = np.quantile(split / (split + check), [0.025, 0.975])
    return float(low), float(high)
