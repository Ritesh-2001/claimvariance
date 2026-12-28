"""Split an answer, check its claims and score it by sentence."""

import hashlib
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from math import exp, isfinite, prod
from typing import Protocol

import numpy as np

from .components import score_moments
from .data import Answer, Question
from .prompts import METHODS, Messages, check_prompt, parse_split, split_prompt
from .sentences import split_sentences
from .store import RunStore, request_key

ATTEMPTS = 2


class ModelError(Exception):
    """A call that failed for a technical reason, such as running out of memory."""


@dataclass(frozen=True)
class Reply:
    text: str
    finished: bool  # False when the token limit cut it off
    input_tokens: int
    output_tokens: int
    seconds: float


@dataclass(frozen=True)
class Verdict:
    margin: float  # log odds of Yes over No, before temperature
    mass: float  # share of all probability on Yes and No together
    input_tokens: int
    output_tokens: int
    seconds: float  # after the shared part
    shared_tokens: int = 0  # input tokens before the statement, the same for every claim
    shared_seconds: float = 0.0


class Model(Protocol):
    name: str  # must identify the exact weights, tokenizer and precision

    def generate(
        self, messages: Messages, *, temperature: float, seed: int, max_tokens: int
    ) -> Reply: ...

    def verdict(self, messages: Messages) -> Verdict: ...


@dataclass(frozen=True)
class Settings:
    seed: int = 20261228
    temperature: float = 0.7
    max_tokens: int = 2048
    splits: int = 6

    def __post_init__(self):
        if self.temperature <= 0 or self.max_tokens < 1 or self.splits < 2:
            raise ValueError("need a positive temperature, a token limit and two splits")


@dataclass(frozen=True)
class Scored:
    """One answer under one split. support is None when a call failed for good.

    status holds one entry per sentence: claims, none (the splitter wrote NONE), skipped (it
    left the sentence out), unreadable (no usable split) or whole (the sentence method). All
    but the first check the original sentence.

    A checking pass covers every claim in one split. It pays for the evidence once, since a
    tool can keep it in memory, plus the rest of each check.
    """

    support: tuple[float, ...] | None
    status: tuple[str, ...]
    claims: int
    split_tokens: int
    check_tokens: int
    split_seconds: float
    check_seconds: float


def _seed(*parts) -> int:
    text = "|".join(map(str, parts))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4])


def _probability(margin: float, temperature: float) -> float:
    x = margin / temperature
    return 1 / (1 + exp(-x)) if x >= 0 else exp(x) / (1 + exp(x))


class Evaluator:
    def __init__(self, model: Model, store: RunStore, settings: Settings | None = None):
        self.model, self.store = model, store
        self.settings = settings or Settings()

    def _call(self, request: dict, note: dict, call) -> dict:
        """Return the saved result, or make the call and save it, including failures."""
        key = request_key(model=self.model.name, **request)
        if saved := self.store.get(key):
            return saved
        try:
            result = asdict(call())
        except ModelError as error:
            result = {"error": str(error)}
        return self.store.put(key, note | result)

    def _split(self, question: Question, answer: Answer, texts, method: str, split: int):
        """Return claims by sentence, tokens, seconds and whether the call itself failed."""
        s, messages = self.settings, split_prompt(method, texts, question.question)
        claims, tokens, seconds, failed = None, 0, 0.0, False
        for attempt in range(ATTEMPTS):
            seed = _seed(s.seed, answer.id, method, split, attempt)
            options = {"temperature": s.temperature, "seed": seed, "max_tokens": s.max_tokens}
            where = {"answer": answer.id, "method": method, "split": split, "attempt": attempt}
            saved = self._call(
                {"kind": "split", "messages": messages, **where, **options},
                {"kind": "split", **where, "seed": seed},
                lambda options=options: self.model.generate(messages, **options),
            )
            failed = "error" in saved
            if failed:
                continue
            tokens += saved["input_tokens"] + saved["output_tokens"]
            seconds += saved["seconds"]
            claims = parse_split(saved["text"], len(texts)) if saved["finished"] else None
            if claims is not None:
                break
        return claims, tokens, seconds, failed

    def _check(self, question: Question, statement: str) -> dict | None:
        messages = check_prompt(question.evidence, question.question, statement)
        for attempt in range(ATTEMPTS):
            saved = self._call(
                {"kind": "check", "messages": messages, "attempt": attempt},
                {"kind": "check", "question": question.id, "attempt": attempt},
                lambda: self._valid_verdict(messages),
            )
            if "error" not in saved:
                return saved
        return None

    def _valid_verdict(self, messages: Messages) -> Verdict:
        verdict = self.model.verdict(messages)
        if not isfinite(verdict.margin) or not 0 <= verdict.mass <= 1 + 1e-6:
            raise ModelError("verdict is not a valid probability")
        return verdict

    def score(self, question: Question, answer: Answer, method: str, split: int = 0) -> Scored:
        if method not in METHODS:
            raise ValueError(f"unknown method {method}")
        if not 0 <= split < (1 if method == "sentence" else self.settings.splits):
            raise ValueError("split number is out of range")
        texts = [s.text for s in split_sentences(answer.text)]
        if not texts:
            raise ValueError(f"answer {answer.id} has no sentences")

        if method == "sentence":
            found, tokens, seconds, failed = None, 0, 0.0, False
        else:
            found, tokens, seconds, failed = self._split(question, answer, texts, method, split)
        if failed:
            return Scored(None, ("failed",) * len(texts), 0, tokens, 0, seconds, 0.0)

        if found is None:
            status = ("whole" if method == "sentence" else "unreadable",) * len(texts)
            units = [[text] for text in texts]
        else:
            status = tuple("skipped" if c is None else "claims" if c else "none" for c in found)
            units = [c or [text] for c, text in zip(found, texts, strict=True)]

        checks = []
        # A claim repeated in another sentence reuses the saved verdict but is still charged,
        # because a tool without this cache would pay for it.
        support, complete = [], True
        for unit in units:
            verdicts = [self._check(question, statement) for statement in unit]
            good = [v for v in verdicts if v is not None]
            complete &= len(good) == len(verdicts)
            checks += good
            support.append(
                prod(_probability(v["margin"], self.settings.temperature) for v in good)
            )
        check_tokens = sum(
            v["input_tokens"] - v["shared_tokens"] + v["output_tokens"] for v in checks
        ) + max((v["shared_tokens"] for v in checks), default=0)
        check_seconds = sum(v["seconds"] for v in checks) + max(
            (v["shared_seconds"] for v in checks), default=0.0
        )
        return Scored(
            tuple(support) if complete else None,
            status,
            sum(len(c) for c in found or [] if c),
            tokens,
            check_tokens,
            seconds,
            check_seconds,
        )


def panel(
    evaluator: Evaluator, questions: Iterable[Question], method: str, unit: str = "tokens"
):
    """Score everything for one splitting method, as input for primary.analyze.

    Returns mean, checking variance, split cost and check cost, each shaped (question,
    system, split). unit is tokens or seconds. A failed score is NaN in all four.
    """
    if method == "sentence":
        raise ValueError("whole sentences have no splits to compare")
    if unit not in ("tokens", "seconds"):
        raise ValueError("unit must be tokens or seconds")
    questions = list(questions)
    systems = {tuple(a.system for a in q.answers) for q in questions}
    if len(systems) != 1:
        raise ValueError("every question needs the same systems in the same order")
    shape = (len(questions), len(next(iter(systems))), evaluator.settings.splits)
    out = np.full((4, *shape), np.nan)
    for i, question in enumerate(questions):
        for j, answer in enumerate(question.answers):
            for k in range(shape[2]):
                scored = evaluator.score(question, answer, method, k)
                if scored.support is not None:
                    moments = score_moments(np.array(scored.support))
                    costs = (getattr(scored, f"{step}_{unit}") for step in ("split", "check"))
                    out[:, i, j, k] = (*moments, *costs)
    return tuple(out)
