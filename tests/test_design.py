from itertools import product

import numpy as np
import pytest

from claimvariance.allocation import (
    Cost,
    Design,
    Noise,
    best_design,
    cost,
    paired_estimates,
    variance,
)
from claimvariance.components import bootstrap_split_share, from_probabilities, from_samples


def test_conditional_scoring_pays_once():
    d = Design(4, 2, 1, "probability")
    assert cost(d, Cost(1, 2, 3)) == 44
    assert variance(d, Noise(1, 2, 3)) == 0.5
    with pytest.raises(ValueError):
        Design(4, 2, 2, "probability")


@pytest.mark.parametrize("mode", ["probability", "sampled"])
@pytest.mark.parametrize("noise", [Noise(0.02, 0.01, 0.03), Noise(0, 0, 0), Noise(0, 0, 0.4)])
def test_planner_matches_exhaustive_replay(mode, noise):
    price = Cost(1, 3, 2)
    for b in [6, 24, 90, 500]:
        actual = best_design(
            noise, price, b, 12, mode=mode, max_splits=3, max_checks=4, pool=10
        )
        candidates = [
            Design(n, k, m, mode)
            for n, k, m in product(
                range(1, 11), range(1, 4), range(1, 5 if mode == "sampled" else 2)
            )
        ]
        expected = min(
            (d for d in candidates if cost(d, price) <= b),
            key=lambda d: (variance(d, noise, 10), cost(d, price), d.splits, d.checks),
        )
        assert actual == expected


def test_replay_limits_and_free_design():
    d = best_design(
        Noise(1, 1, 1), Cost(0, 0, 0), 0, 34, mode="sampled", max_splits=3, max_checks=2
    )
    assert d == Design(34, 3, 2)


def test_paired_question_correction():
    # Two gaps 0 and 1/2, each with variance of the split mean 1/16.
    x = np.array([[[0, 0.5], [0.25, 0.25]], [[0.5, 1], [0.25, 0.25]]])
    v = x * (1 - x)
    a = paired_estimates(x, v)
    assert a.question == 0.0625
    assert a.split == 0.125
    assert a.check == 0.3125
    # Same means with two hard draws replaced by continuous replicate scores.
    b = paired_estimates(np.repeat(x[..., None], 2, axis=-1))
    assert (b.question, b.split, b.check) == (0.0625, 0.125, 0)


def test_signed_estimates_are_retained():
    x = np.tile([[[0, 1], [0, 1]]], (3, 1, 1))
    a = paired_estimates(x, np.zeros_like(x))
    assert a.question < 0 and a.planning().question == 0
    y = np.tile([0, 1], (3, 2, 3, 1))
    b = paired_estimates(y)
    assert b.split < 0 and b.planning().split == 0 and b.check == 1


@pytest.mark.parametrize("x", [-1, np.nan, np.inf])
def test_invalid_inputs(x):
    for f in (Cost, Design, Noise):
        with pytest.raises(ValueError):
            f(1, 1, x)
    with pytest.raises(ValueError):
        from_samples(np.full((2, 2), x))
    with pytest.raises(ValueError):
        best_design(
            Noise(1, 1, 1), Cost(1, 1, 1), x, 3, mode="sampled", max_splits=2, max_checks=3
        )


def test_undefined_share_and_bad_shapes():
    a = np.zeros((3, 2))
    with pytest.raises(ValueError, match="undefined"):
        bootstrap_split_share(a, a, np.random.default_rng(7))
    with pytest.raises(ValueError):
        from_probabilities(a, a + 0.1)
    with pytest.raises(ValueError):
        paired_estimates(a, a)
    with pytest.raises(ValueError):
        bootstrap_split_share(a, a, np.random.default_rng(2), draws=0)


def test_known_two_point_distribution():
    # Equiprobable p=1/4 or 3/4, one sentence. Var(p)=1/16, E[p(1-p)]=3/16.
    rng = np.random.default_rng(72)
    p = rng.choice([0.25, 0.75], (10000, 6))
    c = from_probabilities(p, p * (1 - p))
    assert c.split == pytest.approx(1 / 16, abs=0.001)
    assert c.check == 3 / 16
    assert c.split_share == pytest.approx(0.25, abs=0.005)
