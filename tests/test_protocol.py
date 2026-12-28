import importlib.util
import json
import sys

import pytest

from claimvariance.data import Answer, Question
from claimvariance.evaluator import Reply, Settings, Verdict
from claimvariance.protocol import FROZEN, LOCK, ROOT, fingerprints, verify, verify_data
from claimvariance.runner import run


@pytest.fixture
def study(tmp_path):
    for name in (*FROZEN, LOCK):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name)
    (tmp_path / LOCK).write_text(json.dumps({"files": fingerprints(tmp_path)}))
    return tmp_path


def test_every_frozen_file_exists():
    assert all((ROOT / name).is_file() for name in FROZEN)


def test_real_lock_matches_if_present():
    if (ROOT / LOCK).exists():
        verify()


def test_unchanged_study_passes_and_changes_stop_it(study):
    verify(study)
    (study / FROZEN[0]).write_text("edited")
    with pytest.raises(SystemExit, match=FROZEN[0]):
        verify(study)


def test_no_lock_means_no_run(study):
    (study / LOCK).unlink()
    with pytest.raises(SystemExit, match="not frozen"):
        verify(study)


def test_changed_data_stops(study, tmp_path):
    (study / "docs/data.sha256").write_text("0" * 64 + "  messages.csv\n")
    (tmp_path / "messages.csv").write_text("x")
    with pytest.raises(SystemExit, match="messages.csv"):
        verify_data(tmp_path, study)


class Model:
    name = "fake"
    calls = 0

    def generate(self, messages, **_):
        self.calls += 1
        return Reply("S1:\n- It opened.", True, 10, 5, 0.1)

    def verdict(self, messages):
        self.calls += 1
        return Verdict(1.0, 1.0, 10, 1, 0.1)


def test_run_saves_rows_without_system_names_and_resumes(tmp_path):
    questions = [Question("q", "qa", None, "E.", (Answer("a", "secret-name", "It opened."),))]
    lines, first, second = [], Model(), Model()
    assert run(first, questions, Settings(splits=2), tmp_path, lines.append) == 0
    saved = (tmp_path / "scores.jsonl").read_text()
    assert len(saved.splitlines()) == 5
    assert "secret-name" not in saved + (tmp_path / "calls.jsonl").read_text()
    assert "1/1 questions" in lines[0]
    run(second, questions, Settings(splits=2), tmp_path, lines.append)
    assert first.calls > 0 == second.calls
    assert (tmp_path / "scores.jsonl").read_text() == saved


def test_rehearsal_from_run_to_analysis(tmp_path, monkeypatch, capsys):
    """Invented questions go through the runner and the real analysis script."""

    class Varied(Model):
        def generate(self, messages, *, seed, **_):
            claims = "- It opened.\n" + "- It closed.\n" * (seed % 2)
            return Reply("S1:\n" + claims, True, 10, 5, 0.1)

    questions = [
        Question(
            f"q{i}", "qa", None, f"E{i}.", tuple(Answer(f"{i}{s}", s, "Yes.") for s in "ab")
        )
        for i in range(12)
    ]
    path = ROOT / "scripts/analyze_primary.py"
    spec = importlib.util.spec_from_file_location("analyze_primary", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "verify", lambda: {"model": "fake"})
    monkeypatch.setattr(script, "verify_data", lambda folder: None)
    monkeypatch.setattr(script, "load_answers", lambda folder: questions)
    monkeypatch.setattr(sys, "argv", ["analyze", "--run", str(tmp_path)])

    run(Varied(), questions[:11], Settings(), tmp_path, lambda line: None)
    with pytest.raises(SystemExit, match="not complete"):
        script.main()
    run(Varied(), questions, Settings(), tmp_path, lambda line: None)
    script.main()
    shown = capsys.readouterr().out
    assert shown.count("less noise:") == 4 and "PROVISIONAL" not in shown
