import numpy as np
import pytest

from claimvariance.allocation import (
    Cost,
    Design,
    Noise,
    cost,
    variance,
)
from claimvariance.allocation import best_design as optimize

NOISE = Noise(question=0.04, split=0.02, check=0.02)


def test_variance_and_cost_by_hand():
    d = Design(10, 2, 2)
    assert variance(d, NOISE) == pytest.approx((0.04 + 0.01 + 0.005) / 10)
    assert cost(d, Cost(5, 2, 1)) == 10 * (5 + 2 * (2 + 2))


def test_variance_matches_simulation():
    rng = np.random.default_rng(3)
    d, reps = Design(8, 2, 3), 40000
    q = rng.normal(0, NOISE.question**0.5, (reps, 8, 1, 1))
    s = rng.normal(0, NOISE.split**0.5, (reps, 8, 2, 1))
    c = rng.normal(0, NOISE.check**0.5, (reps, 8, 2, 3))
    assert (q + s + c).mean((1, 2, 3)).var() == pytest.approx(variance(d, NOISE), rel=0.03)


def test_free_unlimited_questions_beat_repeats():
    d = best_design(NOISE, Cost(0, 1, 1), budget=200, max_questions=10**6)
    assert (d.splits, d.checks) == (1, 1)


def test_repeats_pay_once_questions_run_out():
    d = best_design(NOISE, Cost(0, 1, 1), budget=2000, max_questions=68)
    assert d.questions == 68
    assert d.splits > 1


def test_expensive_questions_favour_repeats():
    d = best_design(NOISE, Cost(100, 1, 1), budget=5000, max_questions=10**6)
    assert d.splits > 1


def test_fixed_benchmark_removes_question_noise():
    assert variance(Design(68, 1, 1), NOISE, pool=68) == pytest.approx(0.04 / 68)
    with pytest.raises(ValueError):
        variance(Design(69, 1, 1), NOISE, pool=68)


def test_budget_too_small():
    with pytest.raises(ValueError):
        best_design(NOISE, Cost(1, 1, 1), budget=1, max_questions=5)


def best_design(*args, **kwargs):
    return optimize(*args, **kwargs, mode="sampled", max_splits=20, max_checks=20)
