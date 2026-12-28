"""Replay previously shuffled, held-out evaluation panels without choosing on labels."""

from dataclasses import dataclass

import numpy as np

from .allocation import Design


@dataclass(frozen=True)
class Gaps:
    estimate: float
    reference: float
    human: float


def replay(panel: np.ndarray, human: np.ndarray, d: Design) -> Gaps:
    """Use a common question order and disjoint split halves for one system pair.

    Shape (questions, 2, splits) for probabilities, plus final checks for samples.
    Caller keeps training questions separate and shuffles before policy comparison.
    """
    x = np.asarray(panel, float)
    h = np.asarray(human, float)
    if (
        x.ndim != (3 if d.mode == "probability" else 4)
        or x.shape[1] != 2
        or h.shape != x.shape[:2]
    ):
        raise ValueError("expected aligned question pairs and matching checker mode")
    if any(not np.all((a >= 0) & (a <= 1)) for a in (x, h)):
        raise ValueError("expected scores in [0,1]")
    half = x.shape[2] // 2
    if x.shape[2] % 2 or d.splits > half or d.questions > len(x):
        raise ValueError("insufficient questions or disjoint split halves")
    if x.ndim == 3:
        x = x[..., None]
    if d.checks > x.shape[3]:
        raise ValueError("insufficient checks")

    def gap(a):
        return float((a[:, 0] - a[:, 1]).mean())

    return Gaps(gap(x[: d.questions, :, : d.splits, : d.checks]), gap(x[:, :, half:]), gap(h))
