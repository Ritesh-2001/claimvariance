"""Loader and label tests on invented data."""

import csv
import json
import subprocess
import sys

import pytest

from claimvariance.data import duplicate_groups, load_answers, load_pilot, parse_prompt
from claimvariance.labels import Span, load_spans, unsupported
from claimvariance.sentences import split_sentences

QA = (
    "Briefly answer the following question:\nwhen does the shop open\nBear in mind that your "
    "response should be strictly based on the following three passages:\npassage 1:It opens at "
    "nine.\n\nIn case the passages do not contain the necessary information to answer the "
    'question, please reply with: "Unable to answer based on given passages."\noutput:'
)
NEWS = "Summarize the following news within 20 words:\nA shop opened.\nIt sells tea.\n\noutput:"


def message(thread, role, text, system):
    meta = json.dumps({"model": system, "quality": "good"})
    return {
        "stable_id": f"{thread}-{role}",
        "message_thread_stable_id": thread,
        "role": role,
        "text": text,
        "meta": meta,
    }


def messages():
    rows = []
    for number, prompt in enumerate((QA, NEWS)):
        for system in ("beta", "alpha"):
            thread = f"{number}{system}"
            rows.append(message(thread, "user", prompt, system))
            rows.append(message(thread, "assistant", "It opens at nine. It is big.", system))
    return rows


def span(**changes):
    row = {
        "stable_id": "s1",
        "message_stable_id": "0alpha-assistant",
        "start_pos": 18,
        "end_pos": 28,
        "span_text": "It is big.",
        "label": "Evident Baseless Info",
    }
    return row | changes


def write(folder, name, rows):
    with open(folder / name, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return folder


def test_prompt_parts():
    assert parse_prompt(QA) == ("qa", "when does the shop open", "passage 1:It opens at nine.")
    assert parse_prompt(NEWS) == ("summary", None, "A shop opened.\nIt sells tea.")
    with pytest.raises(ValueError):
        parse_prompt("Write a poem.")


def test_loads_paired_answers(tmp_path):
    questions = load_answers(write(tmp_path, "messages.csv", messages()))
    assert sorted(q.task for q in questions) == ["qa", "summary"]
    assert all([a.system for a in q.answers] == ["alpha", "beta"] for q in questions)
    again = load_answers(write(tmp_path, "messages.csv", messages()[::-1]))
    assert again == questions


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.append(r[0]),
        lambda r: r.pop(),
        lambda r: r[1].update(text="  "),
        lambda r: r[1].update(role="user"),
        lambda r: r[3].update(meta=r[1]["meta"]),
        lambda r: (r.pop(), r.pop()),
        lambda r: [x.pop("meta") for x in r],
    ],
    ids=[
        "duplicate id",
        "no answer",
        "blank answer",
        "two prompts",
        "repeated system",
        "missing system",
        "missing column",
    ],
)
def test_bad_messages_stop(tmp_path, change):
    rows = messages()
    change(rows)
    with pytest.raises(ValueError):
        load_answers(write(tmp_path, "messages.csv", rows))


def test_spans(tmp_path):
    questions = load_answers(write(tmp_path, "messages.csv", messages()))
    spans = load_spans(write(tmp_path, "spans.csv", [span()]), questions)
    assert len(spans) == 4
    assert spans["0alpha-assistant"] == [Span(18, 28, "Evident Baseless Info")]
    assert spans["0beta-assistant"] == []


@pytest.mark.parametrize(
    "change",
    [
        {"message_stable_id": "nobody"},
        {"message_stable_id": "0alpha-user"},
        {"start_pos": 17},
        {"start_pos": 28},
        {"end_pos": 99},
        {"start_pos": -10},
    ],
)
def test_bad_spans_stop(tmp_path, change):
    questions = load_answers(write(tmp_path, "messages.csv", messages()))
    with pytest.raises(ValueError):
        load_spans(write(tmp_path, "spans.csv", [span(**change)]), questions)


def test_marking_sentences():
    answer = "It opens at nine. It is big. Unable to answer."
    sentences = split_sentences(answer)
    assert unsupported(sentences, []) == [False] * 3
    assert unsupported(sentences, [Span(9, 20, "x")]) == [True, True, False]
    # Touching only the final full stop and the space after it does not count.
    assert unsupported(sentences, [Span(16, 18, "x")]) == [False] * 3
    refusal = [Span(29, 46, "Incorrect Refusal")]
    assert unsupported(sentences, refusal) == [False, False, True]
    assert unsupported(sentences, refusal, include_refusals=False) == [False] * 3


def test_duplicate_groups_chain():
    a = "one two three four five six seven eight nine ten"
    texts = [a, "an unrelated line about the weather in spring", a + " eleven", a.upper()]
    assert duplicate_groups(texts) == [0, 1, 0, 0]
    assert duplicate_groups(["", "", "hi", "Hi!"]) == [0, 1, 2, 2]
    with pytest.raises(ValueError):
        duplicate_groups(texts, 0)


def test_pilot_avoids_study_and_test_prompts(tmp_path):
    def news(words):
        return f"Summarize the following news within 9 words:\n{words}\noutput:"

    study = load_answers(write(tmp_path, "messages.csv", messages()))
    prompts = {
        "study": QA,
        "table": "Write an overview.",
        "held": news("this one is in the test split"),
        "partial": news("one system never answered this"),
        "news": news("a bakery closed on friday"),
        "qa": QA.replace("It opens at nine.", "Bees sleep in the hive at night."),
    }
    rows = [
        {"id": f"{key}-{s}", "source_id": key, "model": s, "response": "Yes.", "labels": ["x"]}
        | {"split": "test" if key == "held" else "train"}
        for key in prompts
        for s in ("beta", "alpha", "other")
        if (key, s) != ("partial", "beta")
    ]
    sources = [{"source_id": key, "prompt": prompt} for key, prompt in prompts.items()]
    for name, items in (("response", rows), ("source_info", sources)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    chosen = load_pilot(tmp_path, study, 1, ("beta", "alpha"), seed=1)
    assert sorted(q.id for q in chosen) == ["pilot-news", "pilot-qa"]
    assert [a.system for a in chosen[0].answers] == ["alpha", "beta"]
    with pytest.raises(ValueError):
        load_pilot(tmp_path, study, 2, ("beta", "alpha"), seed=1)


def test_loading_answers_never_loads_labels():
    code = "import sys, claimvariance.data; sys.exit('claimvariance.labels' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
