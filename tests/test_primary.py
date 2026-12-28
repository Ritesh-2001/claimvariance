import numpy as np
import pytest

from claimvariance.allocation import Cost, Design, Noise, cost, variance
from claimvariance.primary import (
    PrimaryResult,
    _t_quantile,
    analyze,
    noise_ratio,
    stress_missing,
)


def panel(seed=0, questions=40, systems=6, splits=6):
    rng = np.random.default_rng(seed)
    shape = (questions, systems, splits)
    mean = rng.uniform(0.6, 0.9, shape)
    return [
        mean,
        rng.uniform(0.01, 0.03, shape),
        rng.uniform(80, 120, shape),
        np.full(shape, 50),
    ]


def run(data, **kwargs):
    return analyze(*data, **kwargs)


def test_ratio_by_hand():
    # Re-split: (1 + 2) / 2. Re-check with 3 checks: 1 + 2 / 3.
    assert noise_ratio(1.0, 2.0, 1.0) == pytest.approx(1.5 / (1 + 2 / 3))


def test_single_noise_source_decides():
    assert noise_ratio(1.0, 0.0, 4.0) == 0.5
    assert noise_ratio(0.0, 1.0, 4.0) == 3.0


@pytest.mark.parametrize("budget", [2, 3])
@pytest.mark.parametrize("price", [0, 1, 4])
def test_matches_general_variance_formula(budget, price):
    noise, costs = Noise(0.05, 0.02, 0.03), Cost(0, price, 1)
    resplit = Design(68, budget, 1)
    recheck = Design(68, 1, budget + (budget - 1) * price)
    assert cost(resplit, costs) == cost(recheck, costs)
    expected = variance(resplit, noise, 68) / variance(recheck, noise, 68)
    assert noise_ratio(noise.split, noise.check, price, budget) == pytest.approx(expected)


@pytest.mark.parametrize("budget, price", [(2, 0.46), (2, 5.9), (3, 0.46), (3, 0.9)])
def test_fractional_checks_match_random_whole_numbers(budget, price):
    rng = np.random.default_rng(6)
    split, check, checks = 0.02, 0.09, budget + (budget - 1) * price
    count = np.floor(checks) + (rng.random(400_000) < checks % 1)
    assert count.mean() == pytest.approx(checks, rel=0.002)
    recheck = rng.normal(0, np.sqrt(split + check / count))
    expected = (split + check) / budget / recheck.var()
    assert noise_ratio(split, check, price, budget) == pytest.approx(expected, rel=0.01)


def test_whole_number_mix_by_hand():
    # 2.46 checks: two for 54% of questions and three for 46%.
    share = 0.54 / 2 + 0.46 / 3
    assert noise_ratio(0.0, 1.0, 0.46) == pytest.approx(0.5 / share)
    assert noise_ratio(0.0, 1.0, 0.46, continuous=True) == pytest.approx(0.5 * 2.46)
    assert noise_ratio(0.0, 1.0, 1 - 1e-12) == pytest.approx(noise_ratio(0.0, 1.0, 1))


@pytest.mark.parametrize("price", [1, 2, 4])
def test_break_even_rule(price):
    edge = price / (2 + price)
    assert noise_ratio(edge, 1, price) == pytest.approx(1)
    assert noise_ratio(edge * 1.1, 1, price) < 1 < noise_ratio(edge * 0.9, 1, price)


def test_noise_equals_average_over_all_pairs():
    data = panel()
    result = run(data)
    d = data[0].var(axis=2, ddof=1).mean(0)
    v = data[1].mean((0, 2))
    pairs = [(a, b) for a in range(6) for b in range(a + 1, 6)]
    assert result.split_noise == pytest.approx(np.mean([d[a] + d[b] for a, b in pairs]))
    assert result.check_noise == pytest.approx(np.mean([v[a] + v[b] for a, b in pairs]))


def test_result_fields_are_consistent():
    r = run(panel())
    assert r.low < r.ratio < r.high
    assert r.checks == pytest.approx(2 + r.cost_ratio)
    assert r.ratio < r.ratio_continuous
    assert (r.questions, r.dropped) == (40, 0)


@pytest.mark.parametrize("df, expected", [(9, 2.2622), (33, 2.0345), (67, 1.9960)])
def test_t_quantile_matches_tables(df, expected):
    assert _t_quantile(df) == pytest.approx(expected, abs=0.001)


def test_verdicts():
    data = panel()
    steady = [np.full_like(data[0], 0.7), *data[1:]]
    assert run(steady).direction == "re-check"
    certain = [data[0], np.zeros_like(data[1]), *data[2:]]
    assert run(certain).direction == "re-split"


def test_missing_question_is_dropped_for_every_system():
    data = panel()
    data[0][3, 2, 1] = np.nan
    kept = [np.delete(a, 3, axis=0) for a in data]
    a, b = run(data), run(kept)
    assert (a.questions, a.dropped) == (39, 1)
    assert a.ratio == pytest.approx(b.ratio)


def test_missing_questions_widen_the_interval():
    rng = np.random.default_rng(8)
    mean = rng.uniform(0.3, 0.7, (40, 2, 4))
    data = [mean, np.full_like(mean, 0.03), np.ones_like(mean), np.ones_like(mean)]
    assert stress_missing(*data) == analyze(*data)
    data[0][5, 1, 2] = np.nan
    plain, stressed = analyze(*data), stress_missing(*data)
    assert stressed.dropped == 1 and stressed.ratio == plain.ratio
    assert stressed.low < plain.low and stressed.high > plain.high


def test_too_much_missing_stops():
    data = panel()
    data[1][:3, 0, 0] = np.nan
    with pytest.raises(ValueError, match="5% limit"):
        run(data)


def test_duplicate_questions_do_not_narrow_the_interval():
    data = panel(questions=20)
    doubled = [np.concatenate([a, a]) for a in data]
    grouped = run(doubled, groups=np.tile(np.arange(20), 2))
    single, naive = run(data), run(doubled)
    assert (grouped.low, grouped.high) == pytest.approx((single.low, single.high))
    assert naive.high - naive.low < grouped.high - grouped.low


@pytest.mark.parametrize(
    "index, value",
    [(0, 1.2), (0, np.inf), (1, -0.1), (1, 0.9), (2, -1), (3, 0)],
)
def test_reject_impossible_values(index, value):
    data = panel()
    data[index] = data[index].astype(float)
    data[index][0, 0, 0] = value
    with pytest.raises(ValueError):
        run(data)


def test_reject_bad_shapes_and_settings():
    data = panel()
    with pytest.raises(ValueError):
        run([a[:, :, :1] for a in data])
    with pytest.raises(ValueError):
        run([data[0][:, :5], *data[1:]])
    with pytest.raises(ValueError):
        run(data, budget=1)
    with pytest.raises(ValueError):
        run(data, groups=np.arange(40) // 5)
    with pytest.raises(ValueError):
        run([np.full_like(data[0], 1.0), np.zeros_like(data[1]), *data[2:]])


@pytest.mark.parametrize(
    "low, high, direction, size",
    [
        (0.94, 0.99, "re-split", "similar"),
        (1.02, 1.05, "re-check", "similar"),
        (0.92, 1.08, "unresolved", "similar"),
        (0.70, 0.80, "re-split", "meaningful"),
        (1.20, 1.40, "re-check", "meaningful"),
        (0.85, 0.95, "re-split", "unresolved"),
        (0.85, 1.05, "unresolved", "unresolved"),
        (0.95, 1.15, "unresolved", "unresolved"),
        (0.90, 1.00, "unresolved", "unresolved"),
        (0.80, 0.90, "re-split", "unresolved"),
        (1 / 0.9, 1.30, "re-check", "unresolved"),
    ],
)
def test_direction_and_size_are_separate(low, high, direction, size):
    rest = dict.fromkeys(PrimaryResult.__dataclass_fields__, 1.0) | {"low": low, "high": high}
    result = PrimaryResult(**rest)
    assert (result.direction, result.size()) == (direction, size)


def test_other_margins():
    rest = dict.fromkeys(PrimaryResult.__dataclass_fields__, 1.0) | {"low": 0.87, "high": 0.93}
    result = PrimaryResult(**rest)
    assert [result.size(m) for m in (0.95, 0.9, 0.85)] == [
        "meaningful",
        "unresolved",
        "similar",
    ]
    with pytest.raises(ValueError):
        result.size(1)
