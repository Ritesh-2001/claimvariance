"""Balanced designs for a paired system comparison."""

from dataclasses import dataclass
from itertools import product
from math import isfinite
from numbers import Integral
from typing import Literal

import numpy as np

from .components import from_probabilities, from_samples

Mode = Literal["sampled", "probability"]


def _count(x: int):
    if isinstance(x, bool) or not isinstance(x, Integral) or x < 1:
        raise ValueError("counts must be positive integers")


def _amount(*values: float):
    if any(not isfinite(x) or x < 0 for x in values):
        raise ValueError("expected finite nonnegative amounts")


@dataclass(frozen=True)
class Noise:
    """Paired gap variance components for planning."""

    question: float
    split: float
    check: float

    def __post_init__(self):
        _amount(self.question, self.split, self.check)


@dataclass(frozen=True)
class Cost:
    """Per paired question, per split and per check pass on that split."""

    question: float
    split: float
    check: float

    def __post_init__(self):
        _amount(self.question, self.split, self.check)


@dataclass(frozen=True)
class Design:
    questions: int
    splits: int
    checks: int
    mode: Mode = "sampled"

    def __post_init__(self):
        for x in (self.questions, self.splits, self.checks):
            _count(x)
        if self.mode not in ("sampled", "probability"):
            raise ValueError("unknown checker mode")
        if self.mode == "probability" and self.checks != 1:
            raise ValueError("probability scoring needs exactly one pass")


@dataclass(frozen=True)
class Estimates:
    """Signed estimates for reporting. Clip only for design selection."""

    question: float
    split: float
    check: float

    def planning(self) -> Noise:
        return Noise(*(max(x, 0.0) for x in (self.question, self.split, self.check)))


def paired_estimates(scores: np.ndarray, check_var: np.ndarray | None = None) -> Estimates:
    """Independent evaluation draws per system, paired by question.

    Provide [question, 2, split] conditional means and variances, or
    [question, 2, split, check] sampled scores alone. Probability mode
    reports hypothetical check noise but does not subtract it from means.
    """
    a = np.asarray(scores, dtype=float)
    if a.ndim != (4 if check_var is None else 3) or a.shape[1] != 2 or a.shape[0] < 2:
        raise ValueError("need at least two questions and exactly two systems")
    if check_var is None:
        c = from_samples(a)
        within = 2 * (c.split + c.check / a.shape[-1])
    else:
        c = from_probabilities(a, check_var)
        within = 2 * c.split
    means = a.reshape(*a.shape[:2], -1).mean(-1)
    between = float((means[:, 0] - means[:, 1]).var(ddof=1))
    return Estimates(between - within / a.shape[2], 2 * c.split, 2 * c.check)


def variance(d: Design, noise: Noise, pool: int | None = None) -> float:
    """Simple random sampling, optionally without replacement from a fixed pool."""
    if pool is not None:
        _count(pool)
        if d.questions > pool:
            raise ValueError("design exceeds pool")
    question = noise.question * (1 if pool is None else 1 - d.questions / pool)
    check = noise.check / d.checks if d.mode == "sampled" else 0.0
    return (question + (noise.split + check) / d.splits) / d.questions


def cost(d: Design, price: Cost) -> float:
    return d.questions * (price.question + d.splits * (price.split + d.checks * price.check))


def best_design(
    noise: Noise,
    price: Cost,
    budget: float,
    max_questions: int,
    *,
    mode: Mode,
    max_splits: int,
    max_checks: int,
    pool: int | None = None,
) -> Design:
    """Minimize variance within caller-supplied replay limits, then cost."""
    _amount(budget)
    _count(max_questions)
    _count(max_splits)
    _count(max_checks)
    if pool is not None:
        _count(pool)
        max_questions = min(max_questions, pool)
    options = []
    checks = 1 if mode == "probability" else max_checks
    for k, m in product(range(1, max_splits + 1), range(1, checks + 1)):
        one = Design(1, k, m, mode)
        each = cost(one, price)
        if each > budget:
            continue
        # For fixed k,m variance decreases in n unless all noise vanishes.
        n = max_questions
        if each and each * n > budget:
            n = min(n, int(budget / each) + 1)
            while n * each > budget:
                n -= 1
        d = Design(n, k, m, mode)
        if variance(one, noise, pool) == variance(d, noise, pool):
            d = one
        options.append((variance(d, noise, pool), cost(d, price), k, m, d))
    if not options:
        raise ValueError("budget does not cover one question")
    return min(options, key=lambda o: o[:4])[-1]
