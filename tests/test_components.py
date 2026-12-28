import numpy as np
import pytest

from claimvariance.components import (
    bootstrap_split_share,
    from_probabilities,
    from_samples,
    score_moments,
)


def test_moments_by_hand():
    mean, var = score_moments(np.array([1.0, 0.5]))
    assert mean == 0.75
    assert var == pytest.approx(0.25 / 4)


@pytest.mark.parametrize("bad", [[], [1.2], [-0.1], [float("nan")]])
def test_moments_reject_bad_input(bad):
    with pytest.raises(ValueError):
        score_moments(np.array(bad))


def test_certain_verdicts_leave_only_split_noise():
    mean = np.array([[0.0, 1.0], [1.0, 0.0]])
    c = from_probabilities(mean, np.zeros_like(mean))
    assert c.check == 0
    assert c.split_share == 1


def test_identical_splits_leave_only_check_noise():
    c = from_probabilities(np.full((3, 4), 0.5), np.full((3, 4), 0.05))
    assert c.split == 0
    assert c.split_share == 0


def test_sampled_and_probability_estimates_agree():
    rng = np.random.default_rng(1)
    p = rng.beta(4, 1, size=(4000, 4, 5))  # answer, split, sentence
    exact = from_probabilities(p.mean(-1), (p * (1 - p)).sum(-1) / 25)
    draws = rng.random((4000, 4, 6, 5)) < p[:, :, None, :]
    sampled = from_samples(draws.mean(-1))
    assert sampled.split == pytest.approx(exact.split, rel=0.06)
    assert sampled.check == pytest.approx(exact.check, rel=0.03)


def test_interval_contains_point_estimate():
    rng = np.random.default_rng(2)
    mean, var = rng.uniform(0.1, 0.9, (40, 6, 4)), np.full((40, 6, 4), 0.08)
    low, high = bootstrap_split_share(mean, var, rng)
    assert low < from_probabilities(mean, var).split_share < high


def test_needs_repeats():
    with pytest.raises(ValueError):
        from_probabilities(np.ones((3, 1)), np.ones((3, 1)))
    with pytest.raises(ValueError):
        from_samples(np.ones((3, 2, 1)))
