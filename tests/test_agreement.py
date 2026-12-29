import importlib.util
import json
import sys

import numpy as np
import pytest

from claimvariance import agreement as ag
from claimvariance.data import Answer, Question
from claimvariance.primary import noise_ratio
from claimvariance.protocol import LABEL_FROZEN, LABEL_LOCK, ROOT, fingerprints, verify


def test_confusion_and_rates_by_hand():
    support = [[0.2, 0.4], [0.9, 0.9], [1.0, 1.0], [0.5, 0.7]]
    counts = ag.confusion(support, np.array([True, True, False, False]), [0, 0, 0, 1])
    assert counts == pytest.approx(np.array([[0.8, 1.2, 0, 1.0], [0, 0, 0.4, 0.6]]))
    total = counts.sum(0)
    assert ag.precision(total) == pytest.approx(0.8 / 1.2)
    assert ag.recall(total) == pytest.approx(0.4)
    assert ag.f1(total) == pytest.approx(1.6 / 3.2)
    assert ag.balanced_accuracy(total) == pytest.approx((0.4 + 0.8) / 2)


def test_expected_counts_match_sampled_runs():
    rng = np.random.default_rng(1)
    support, bad = rng.random((30, 3)), rng.random(30) < 0.4
    split = rng.integers(3, size=(40_000, 1))
    flagged = rng.random((40_000, 30)) > support[np.arange(30), split]
    expected = ag.confusion(support, bad, np.zeros(30, int))[0]
    assert (flagged & bad).sum(1).mean() == pytest.approx(expected[0], abs=0.05)
    assert (flagged & ~bad).sum(1).mean() == pytest.approx(expected[2], abs=0.05)


def test_strictness_alone_does_not_help():
    bad, place = np.arange(200) % 4 == 0, np.arange(200) // 10
    for level in (0.0, 0.3, 1.0):
        counts = ag.confusion(np.full((200, 1), level), bad, place)
        assert ag.balanced_accuracy(counts.sum(0)) == pytest.approx(0.5)


def test_ranking():
    bad, place = np.array([True, False] * 20), np.repeat(np.arange(20), 2)
    good = np.where(bad, 0.2, 0.8)[:, None]
    assert ag.ranking(good, bad, place).value == 1
    assert ag.ranking(1 - good, bad, place).value == 0
    assert ag.ranking(np.full((40, 2), 0.5), bad, place).value == 0.5
    rng = np.random.default_rng(2)
    noisy = rng.integers(5, size=40) / 4
    wins = [(a > b) + (a == b) / 2 for a in noisy[~bad] for b in noisy[bad]]
    assert ag.ranking(noisy[:, None], bad, place).value == pytest.approx(np.mean(wins))


def test_difference_is_paired():
    rng = np.random.default_rng(3)
    bad, place = rng.random(400) < 0.3, np.arange(400) // 10
    p = np.clip(rng.random((400, 2)) - 0.3 * bad[:, None], 0, 1)
    a = ag.confusion(p, bad, place)
    same = ag.difference(ag.balanced_accuracy, a, a)
    assert (same.value, same.low, same.high) == (0, 0, 0)
    better = ag.confusion(np.where(bad[:, None], p / 2, p), bad, place)
    assert ag.difference(ag.balanced_accuracy, better, a).low > 0
    with pytest.raises(ValueError, match="same sentences"):
        ag.difference(ag.f1, a, ag.confusion(p, ~bad, place))


def invented(rng, questions=40, splits=6):
    m = np.clip(rng.normal([[[0.7], [0.6], [0.65]]], 0.08, (questions, 3, splits)), 0.05, 0.95)
    return m, m * (1 - m) / 5, rng.integers(0, 6, (questions, 3)) / 5


def test_gap_noise_matches_sampled_reruns():
    rng = np.random.default_rng(4)
    m, v, h = invented(rng)
    pair = ag.system_gaps(m, v, h, {"tokens": 1.0})[0]
    n, runs = len(m), 40_000
    # Fresh normal draws with the noise the formulas assume, in place of new model runs.
    center, spread = m.mean(2)[:, :2], np.sqrt(m.var(2, ddof=1)[:, :2])
    check = np.sqrt(v.mean(2)[:, :2])
    sign = np.array([1, -1])
    prefer = np.sign(pair.human.value)
    for design, splits, checks in (
        ("one pass", 1, 1),
        ("re-split", 2, 1),
        ("re-check, tokens", 1, 3),
    ):
        noise = np.sqrt(spread**2 / splits + check**2 / splits / checks)
        gap = ((center + noise * rng.normal(size=(runs, n, 2))) @ sign).mean(1)
        assert gap.var() == pytest.approx(pair.rerun[design], rel=0.04)
        wrong = np.mean(np.sign(gap) != prefer)
        assert wrong == pytest.approx(pair.wrong_winner(design), abs=0.01)
    d, c = m.var(2, ddof=1)[:, :2].sum(1).mean(), v.mean(2)[:, :2].sum(1).mean()
    assert pair.rerun["re-split"] / pair.rerun["re-check, tokens"] == pytest.approx(
        noise_ratio(d, c, 1.0)
    )


def test_bias_squared_is_unbiased():
    rng = np.random.default_rng(5)
    center, human = rng.uniform(0.35, 0.65, (12, 2)), rng.uniform(0.3, 0.8, (12, 2))
    truth = ((center - human) @ [1, -1]).mean() ** 2
    found = []
    for _ in range(4000):
        m = center[..., None] + rng.normal(0, 0.06, (12, 2, 3))
        found.append(ag.system_gaps(m, np.zeros_like(m), human, {})[0].bias_squared)
    assert np.mean(found) == pytest.approx(truth, abs=4 * np.std(found) / 4000**0.5)
    assert np.std(found) > 0


def test_one_split_and_ties():
    rng = np.random.default_rng(6)
    m, v, h = invented(rng, splits=1)
    h[:] = 0.5
    pairs = ag.system_gaps(m, v, h, {"tokens": 1.0})
    assert len(pairs) == 3 and list(pairs[0].rerun) == ["one pass"]
    assert np.isnan(pairs[0].wrong_winner("one pass"))


def test_bad_input():
    rng = np.random.default_rng(7)
    m, v, h = invented(rng)
    with pytest.raises(ValueError):
        ag.system_gaps(m, v, h[:-1], {})
    m[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="missing"):
        ag.system_gaps(m, v, h, {})
    with pytest.raises(ValueError):
        ag.confusion([[0.5]], np.array([1]), [0])  # labels must be true or false
    with pytest.raises(ValueError, match="at least"):
        ag.estimate(ag.f1, np.ones((3, 4)))


def test_label_lock(tmp_path):
    for name in LABEL_FROZEN:
        assert name.endswith("lock.json") or (ROOT / name).is_file()
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name)
    with pytest.raises(SystemExit, match="not frozen"):
        verify(tmp_path, LABEL_LOCK, LABEL_FROZEN)
    lock = {"files": fingerprints(tmp_path, LABEL_FROZEN)}
    (tmp_path / LABEL_LOCK).write_text(json.dumps(lock))
    verify(tmp_path, LABEL_LOCK, LABEL_FROZEN)
    (tmp_path / LABEL_FROZEN[0]).write_text("edited")
    with pytest.raises(SystemExit, match="Changed"):
        verify(tmp_path, LABEL_LOCK, LABEL_FROZEN)


def test_real_label_lock_matches_if_present():
    if (ROOT / LABEL_LOCK).exists():
        verify(ROOT, LABEL_LOCK, LABEL_FROZEN)


def test_rehearsal_on_invented_answers(tmp_path, monkeypatch, capsys):
    """Invented answers, marks and scores go through the real script."""
    text = "It opened in May. It closed in June."
    questions, scores = [], []
    spans = ["stable_id,message_stable_id,start_pos,end_pos,span_text,label,reasoning"]
    rng = np.random.default_rng(8)
    for q in range(12):
        answers = tuple(Answer(f"{q}{s}", s, text) for s in "ab")
        questions.append(Question(f"q{q}", "qa" if q % 2 else "summary", None, "E.", answers))
        for a in answers:
            wrong = a.system == "b" or q % 4 == 0
            if wrong:
                label = "Incorrect Refusal" if q == 1 else "Contradiction"
                spans.append(f"s{a.id},{a.id},18,36,It closed in June.,{label},")
            for method, splits in (("small", 6), ("self_contained", 6), ("sentence", 1)):
                for split in range(splits):
                    second = 0.2 if wrong and method == "small" else 0.6
                    row = {
                        "answer": a.id,
                        "method": method,
                        "split": split,
                        "support": [0.9, second + 0.1 * rng.random()],
                        "split_tokens": 1,
                        "check_tokens": 2,
                        "split_seconds": 5,
                        "check_seconds": 1,
                    }
                    scores.append(json.dumps(row))
    (tmp_path / "spans.csv").write_text("\n".join(spans) + "\n")
    (tmp_path / "scores.jsonl").write_text("\n".join(scores) + "\n")

    path = ROOT / "scripts/analyze_labels.py"
    spec = importlib.util.spec_from_file_location("analyze_labels", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "verify_labels", lambda run: None)
    monkeypatch.setattr(script, "verify_data", lambda folder: None)
    monkeypatch.setattr(script, "load_answers", lambda folder: questions)
    monkeypatch.setattr(
        sys, "argv", ["labels", "--run", str(tmp_path), "--data", str(tmp_path)]
    )
    monkeypatch.setattr(ag, "MIN_GROUPS", 5)
    script.main()
    shown = capsys.readouterr().out
    # 12 marks for system b and 3 for system a, among 48 sentences.
    assert "48 sentences, 31.2% marked" in shown
    assert "48 sentences, 29.2% marked" in shown
    assert shown.count("MAIN: small minus sentence") == 4
    assert "small agrees better" in shown
    assert "a minus b: people 0.375" in shown
