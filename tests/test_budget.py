import importlib.util
import json
import sys
from itertools import combinations

import numpy as np
import pytest

from claimvariance import budget as bt
from claimvariance.allocation import Cost, Design, Noise, best_design
from claimvariance.data import Answer, Question
from claimvariance.protocol import ROOT
from claimvariance.replay import replay

TASK = np.array(["qa"] * 39 + ["summary"] * 29)


def study(seed=0, systems=3):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.3, 0.8, (68, systems, 1))
    mean = np.clip(base + rng.normal(0, 0.08, (68, systems, 6)), 0.02, 0.98)
    return [
        mean,
        mean * (1 - mean) / 5,
        rng.integers(0, 6, (68, systems)) / 5,
        rng.uniform(0.5, 1.5, mean.shape) * 0.5,
        rng.uniform(0.5, 1.5, mean.shape),
        TASK,
    ]


def test_halves_are_equal_balanced_and_separate():
    halves = bt.divide(TASK, 50, np.random.default_rng(1))
    assert np.all(halves.member.sum(1) == 34)
    assert np.all(halves.member[::2] ^ halves.member[1::2])
    assert set((halves.member & (TASK == "qa")).sum(1)) == {19, 20}
    for used, reference in zip(halves.used, halves.reference, strict=True):
        assert not set(bt.SUBSETS[used[2]]) & set(bt.SUBSETS[reference])
        assert set(bt.SUBSETS[used[0]]) < set(bt.SUBSETS[used[1]]) < set(bt.SUBSETS[used[2]])


def test_planner_matches_the_scalar_planner():
    data = study(2)
    halves = bt.divide(TASK, 3, np.random.default_rng(3))
    outcome = bt.judge(bt.prepare(*data), halves)
    mean, check, _, b, c, _ = data
    pick = np.zeros((3, 5, 9))
    for row, member in enumerate(halves.member):
        plan = ~member
        assert np.array_equal(plan, halves.member[row ^ 1])
        gaps = [mean[plan, i] - mean[plan, j] for i, j in combinations(range(3), 2)]
        d = 2 * mean[plan].var(2, ddof=1).mean()
        q = np.mean([g.mean(1).var(ddof=1) for g in gaps]) - d / 6
        noise = Noise(max(q, 0), d, 2 * check[plan].mean())
        one = b[plan].mean() + c[plan].mean()
        for i, price in enumerate(bt.PRICES):
            for j, budget in enumerate(bt.BUDGETS):
                cost = Cost(price * one, b[plan].mean(), c[plan].mean())
                best = best_design(
                    noise, cost, budget * 34 * one, 34,
                    mode="sampled", max_splits=3, max_checks=3, pool=34,
                )  # fmt: skip
                pick[i, j, bt.DESIGNS.index((best.splits, best.checks))] += 1 / 6
    assert outcome.chosen == pytest.approx(pick)


def test_error_matches_random_replays():
    """Replay one half many times with drawn questions and verdict noise."""
    data = study(4, systems=2)
    halves = bt.divide(TASK, 1, np.random.default_rng(5))
    panel, rng = bt.prepare(*data), np.random.default_rng(6)
    outcome = bt.judge(panel, halves)
    price, budget = (bt.PRICES.index(bt.MAIN[0]), bt.BUDGETS.index(bt.MAIN[1]))
    for policy, (k, m) in enumerate(bt.POLICIES.values(), 1):
        errors = np.zeros((2, 2))
        for row, member in enumerate(halves.member):
            plan = ~member
            b, c = data[3][plan].mean(), data[4][plan].mean()
            n = min(
                34, int(bt.MAIN[1] * 34 * (b + c) / (bt.MAIN[0] * (b + c) + k * (b + m * c)))
            )
            chain = [set(bt.SUBSETS[s]) for s in halves.used[row]]
            first = [*chain[0], *(chain[1] - chain[0]), *(chain[2] - chain[1])]
            order = [*first, *bt.SUBSETS[halves.reference[row]]]
            x, v = data[0][member][:, :, order], data[1][member][:, :, order]
            found = []
            for _ in range(6000):
                pick = rng.permutation(34)
                gaps = replay(x[pick], data[2][member][pick], Design(n, k, 1, "probability"))
                var = v[pick][:n, :, :k].sum() / (n * k) ** 2 / m
                value = gaps.estimate + rng.normal(0, var**0.5)
                found.append(((value - gaps.reference) ** 2, (value - gaps.human) ** 2))
            errors[row] = np.mean(found, axis=0)
        expected = [
            outcome.evaluator[policy, price, budget],
            outcome.human[policy, price, budget],
        ]
        assert errors.mean(0) == pytest.approx(expected, rel=0.05)


def test_copies_weigh_like_repeated_questions():
    panel = bt.prepare(*study(7))
    halves = bt.divide(TASK, 4, np.random.default_rng(8))
    plain = bt.judge(panel, halves)
    double = bt.judge(panel, halves, np.full(68, 2))
    assert double.evaluator == pytest.approx(plain.evaluator)
    weight = np.ones(68)
    weight[halves.member[0]] = 3  # equal weights inside each half change nothing
    one = bt.Divisions(halves.member[:2], halves.used[:2], halves.reference[:2])
    assert bt.judge(panel, one, weight).human == pytest.approx(bt.judge(panel, one).human)


def test_free_questions_come_first():
    outcome = bt.judge(bt.prepare(*study(9)), bt.divide(TASK, 5, np.random.default_rng(1)))
    assert np.all(outcome.ratio[1] == 1)
    assert outcome.chosen[0, :2, 0].min() == 1  # free questions, small budget
    assert outcome.questions[1, 0, 2] == 34
    assert outcome.ratio[0, 0, 4] < 1  # money left once every question is used


def test_jackknife_surrounds_the_estimate():
    panel = bt.prepare(*study(10))
    halves = bt.divide(TASK, 10, np.random.default_rng(2))
    ratio, human = bt.jackknife(panel, halves)
    outcome = bt.judge(panel, halves)
    assert np.all((ratio[0] <= outcome.ratio + 1e-12) & (outcome.ratio <= ratio[1] + 1e-12))
    assert ratio[0][2, 1, 2] < outcome.ratio[2, 1, 2] < ratio[1][2, 1, 2]
    assert np.all(human[:, 1] == 0)


def test_reading_saving_by_hand():
    # With V = 2D, two splits need two checks each (cost 4.2) and three need one (3.3).
    k, m, saved = bt.reading_saving(1, 2, 0.1, 1)
    assert (k, m) == (3, 1) and saved == pytest.approx(1 - 1.1 / 3.3)
    with pytest.raises(ValueError):
        bt.reading_saving(0, 1, 1, 1)


def test_bad_input():
    data = study(11)
    data[0][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="complete"):
        bt.prepare(*data)
    with pytest.raises(ValueError, match="questions"):
        bt.prepare(*(a[:60] for a in study(11)))


def test_rehearsal_on_invented_answers(tmp_path, monkeypatch, capsys):
    """Invented answers, marks and scores go through the real script."""
    rng = np.random.default_rng(12)
    questions, scores = [], []
    spans = ["stable_id,message_stable_id,start_pos,end_pos,span_text,label,reasoning"]
    for q, task in enumerate(TASK):
        answers = tuple(Answer(f"{q}{s}", s, "It opened. It closed.") for s in "abc")
        questions.append(Question(f"q{q}", str(task), None, "E.", answers))
        for a in answers:
            if rng.random() < 0.3:
                spans.append(f"s{a.id},{a.id},11,21,It closed.,Contradiction,")
            for method, splits in (("small", 6), ("self_contained", 6), ("sentence", 1)):
                for split in range(splits):
                    costs = {
                        f"{x}_{u}": 1 for x in ("split", "check") for u in ("tokens", "seconds")
                    }
                    row = {"answer": a.id, "method": method, "split": split, **costs}
                    scores.append(json.dumps(row | {"support": list(rng.uniform(0.2, 0.9, 2))}))
    (tmp_path / "spans.csv").write_text("\n".join(spans) + "\n")
    (tmp_path / "scores.jsonl").write_text("\n".join(scores) + "\n")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "budget_run", ROOT / "scripts/analyze_budget.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "verify_labels", lambda run: None)
    monkeypatch.setattr(script, "verify_data", lambda folder: None)
    monkeypatch.setattr(script, "load_answers", lambda folder: questions)
    monkeypatch.setattr(script, "DIVISIONS", 5)
    monkeypatch.setattr(
        sys, "argv", ["budget", "--run", str(tmp_path), "--data", str(tmp_path)]
    )
    script.main()
    shown = capsys.readouterr().out
    assert shown.count("MAIN, question price 5, budget 1.0") == 1
    assert shown.count("planner:") == 3 * 15 * 2 and "nan" not in shown
