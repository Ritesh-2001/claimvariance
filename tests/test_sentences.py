import random

import pytest

from claimvariance.sentences import split_sentences


def texts(answer):
    return [s.text for s in split_sentences(answer)]


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("The shop opened. It closed.", ["The shop opened.", "It closed."]),
        ("Is it open? Yes! Go in.", ["Is it open?", "Yes!", "Go in."]),
        ('She said "Stop." He did.', ['She said "Stop."', "He did."]),
        ("It rose 3.5 percent in 2.0 hours.", ["It rose 3.5 percent in 2.0 hours."]),
        ("Dr. Lee met Mrs. Roy.", ["Dr. Lee met Mrs. Roy."]),
        ("J. K. Moss wrote it. It sold.", ["J. K. Moss wrote it.", "It sold."]),
        ("The U.S. Senate voted.", ["The U.S. Senate voted."]),
        ("It opens on Jan. 5. Come early.", ["It opens on Jan. 5.", "Come early."]),
        (
            "Steps:\n1. Boil water. Wait.\n2. Add salt.",
            ["Steps:", "1. Boil water.", "Wait.", "2. Add salt."],
        ),
        ("**1.** Boil water.", ["**1.** Boil water."]),
        ("- First item\n- Second item", ["- First item", "- Second item"]),
        ("Wait... Then go.", ["Wait...", "Then go."]),
        ("One line\n\n---\n\nNext line", ["One line", "Next line"]),
        ("It is **big.** It is red.", ["It is **big.**", "It is red."]),
        ("no capital. still one", ["no capital. still one"]),
        ("Open at 9 a.m. Bring food.", ["Open at 9 a.m.", "Bring food."]),
        ("Café réouvert. Économique.", ["Café réouvert.", "Économique."]),
        ("It is red. (Passage 3)", ["It is red. (Passage 3)"]),
        ("Red. (Passages 1, 2) It is big.", ["Red. (Passages 1, 2)", "It is big."]),
        ("It is red. (So they say.)", ["It is red.", "(So they say.)"]),
        ("", []),
        (" \n--\n", []),
    ],
)
def test_examples(answer, expected):
    assert texts(answer) == expected


def test_positions_and_full_coverage():
    rng = random.Random(4)
    parts = [
        "Dr. ",
        "1. ",
        "The end. ",
        "\n",
        "\r\n",
        "a.m. ",
        "“Yes.” ",
        "3.5 ",
        "— ",
        "Été! ",
        "x",
    ]
    for _ in range(2000):
        answer = "".join(rng.choices(parts, k=rng.randint(0, 15)))
        covered, last = set(), 0
        for s in split_sentences(answer):
            assert s.text == answer[s.start : s.end] == s.text.strip()
            assert s.start >= last
            last = s.end
            covered.update(range(s.start, s.end))
        assert all(i in covered for i, c in enumerate(answer) if c.isalnum())
