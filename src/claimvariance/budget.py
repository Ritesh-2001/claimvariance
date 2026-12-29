"""Held-out test of the budget planner: more questions, more splits or more checks?

Noise and costs are estimated on one half of the questions, which picks a design. The
design is then judged on the other half. Its expected squared error is worked out exactly
from the saved scores, by averaging over which questions are drawn and over check noise.
"""

from dataclasses import dataclass
from itertools import combinations, product
from math import ceil

import numpy as np

from .primary import _t_quantile

SPLITS, HALF = 6, 34
MAX_SPLITS, MAX_CHECKS = 3, 3
BUDGETS = (0.25, 0.5, 1.0, 2.0, 3.0)  # multiples of one pass over the held-out half
PRICES = (0, 1, 5)  # price of a new question, in passes
DIVISIONS = 200
MAIN, SECOND = (5, 1.0), (5, 3.0)  # price and budget of the two planned comparisons
POLICIES = {"more questions": (1, 1), "repeat splits": (3, 1), "repeat checks": (1, 3)}
DESIGNS = tuple(product(range(1, MAX_SPLITS + 1), range(1, MAX_CHECKS + 1)))
SUBSETS = tuple(c for k in range(1, MAX_SPLITS + 1) for c in combinations(range(SPLITS), k))
_PLACE = {subset: i for i, subset in enumerate(SUBSETS)}


@dataclass(frozen=True)
class Panel:
    """Per-question columns, so that every step below is a weighted average."""

    columns: np.ndarray
    parts: dict[str, slice]
    task: np.ndarray


def prepare(mean, check_var, human, split_cost, check_cost, task) -> Panel:
    """Scores and costs are shaped (question, system, split), human (question, system)."""
    m, v, b, c = (np.asarray(a, float) for a in (mean, check_var, split_cost, check_cost))
    h, task = np.asarray(human, float), np.asarray(task)
    if m.ndim != 3 or m.shape[0] != 2 * HALF or m.shape[2] != SPLITS or m.shape[1] < 2:
        raise ValueError(f"need {2 * HALF} questions, two systems and {SPLITS} splits")
    if any(a.shape != m.shape for a in (v, b, c)) or h.shape != m.shape[:2]:
        raise ValueError("arrays must match")
    if task.shape != m.shape[:1] or any(not np.all((a >= 0) & (a <= 1)) for a in (m, v, h)):
        raise ValueError("need one task per question and complete scores in [0, 1]")
    if not np.all((b >= 0) & np.isfinite(b)) or not np.all((c > 0) & np.isfinite(c)):
        raise ValueError("costs must be positive")
    first, second = np.triu_indices(m.shape[1], 1)
    gap = m[:, first] - m[:, second]
    noise = v[:, first] + v[:, second]
    subset = np.stack([gap[..., list(s)].mean(2) for s in SUBSETS], axis=1)
    whole = gap.mean(2)
    blocks = {
        "subset": subset.reshape(len(m), -1),
        "square": (subset**2).mean(2),
        "check": np.stack([noise[..., list(s)].mean((1, 2)) for s in SUBSETS], axis=1),
        "human": h[:, first] - h[:, second],
        "gap": whole,
        "gap_square": (whole**2).mean(1)[:, None],
        "D": 2 * m.var(2, ddof=1).mean(1)[:, None],
        "V": 2 * v.mean((1, 2))[:, None],
        "b": b.mean((1, 2))[:, None],
        "c": c.mean((1, 2))[:, None],
    }
    parts, start = {}, 0
    for name, block in blocks.items():
        parts[name] = slice(start, start + block.shape[1])
        start += block.shape[1]
    return Panel(np.concatenate(list(blocks.values()), axis=1), parts, task)


@dataclass(frozen=True)
class Divisions:
    """Rows 2i and 2i+1 are the two halves of division i. Splits are shuffled each time."""

    member: np.ndarray
    used: np.ndarray  # subset holding the first k test splits, by row and k
    reference: np.ndarray  # subset holding the other three splits


def divide(task, count: int, rng: np.random.Generator) -> Divisions:
    """Balance tasks as evenly as odd counts allow."""
    task = np.asarray(task)
    member, used, reference = [], [], []
    for _ in range(count):
        half, extra = np.zeros(len(task), bool), bool(rng.integers(2))
        for name in np.unique(task):
            own = rng.permutation(np.flatnonzero(task == name))
            size = ceil(len(own) / 2) if extra else len(own) // 2
            extra ^= len(own) % 2 == 1
            half[own[:size]] = True
        if half.sum() != HALF:
            raise ValueError("tasks cannot be divided into equal halves")
        for side in (half, ~half):
            order = rng.permutation(SPLITS)
            member.append(side)
            used.append([_PLACE[tuple(sorted(order[:k]))] for k in (1, 2, 3)])
            reference.append(_PLACE[tuple(sorted(order[3:]))])
    return Divisions(np.array(member), np.array(used), np.array(reference))


@dataclass(frozen=True)
class Outcome:
    """Axes: policy (planner first, then POLICIES), price, budget. Averaged over halves."""

    evaluator: np.ndarray  # squared error against the evaluator's other three splits
    human: np.ndarray  # squared error against the human gap
    questions: np.ndarray
    chosen: np.ndarray  # share of halves picking each of DESIGNS, by price and budget

    @property
    def ratio(self) -> np.ndarray:
        """Each policy's error over that of spending on more questions."""
        return self.evaluator / self.evaluator[1]


def judge(panel: Panel, halves: Divisions, weight=None) -> Outcome:
    """Run every division. weight can leave a question out or count it more
    than once. Its copies stay in the same half, so nothing leaks from planning to test.
    """
    weight = np.ones(len(panel.columns)) if weight is None else np.asarray(weight, float)
    share = halves.member * weight
    share = share / share.sum(1, keepdims=True)
    average = share @ panel.columns
    part = {name: average[:, where] for name, where in panel.parts.items()}
    rows, unbiased = np.arange(len(share)), HALF / (HALF - 1)
    other = rows ^ 1  # the planning half for each test half

    # Planning half.
    d, v, b, c = (part[name][other, 0] for name in "DVbc")
    spread = part["gap_square"][:, 0] - (part["gap"] ** 2).mean(1)
    q = np.maximum(unbiased * spread[other] - d / SPLITS, 0)
    k, m = np.array(DESIGNS).T
    unit = (b + c)[:, None]
    price = np.array(PRICES)[:, None, None, None] * unit
    each = price + k * (b[:, None] + m * c[:, None])  # (price, 1, row, design)
    money = np.array(BUDGETS)[:, None, None] * HALF * unit
    n = np.minimum(np.floor(money / each + 1e-9), HALF)  # (price, budget, row, design)
    inner = d[:, None] / k + v[:, None] / (k * m)
    with np.errstate(divide="ignore", invalid="ignore"):
        planned = np.where(n > 0, (q[:, None] * (1 - n / HALF) + inner) / n, np.inf)
    best = planned.argmin(-1)

    # Test half. Expected error for each design, averaged over system pairs.
    pairs = part["gap"].shape[1]
    subset = part["subset"].reshape(len(share), len(SUBSETS), pairs)
    center = subset[rows[:, None], halves.used]
    square = part["square"][rows[:, None], halves.used]
    vary = unbiased * (square - (center**2).mean(2))
    check = part["check"][rows[:, None], halves.used]
    targets = subset[rows, halves.reference], part["human"]
    results = []
    with np.errstate(divide="ignore", invalid="ignore"):
        noise = (vary[:, k - 1] * (1 - n / HALF) + check[:, k - 1] / (k * m)) / n
    for target in targets:
        bias = ((center - target[:, None]) ** 2).mean(2)[:, k - 1]
        results.append(bias + noise)
    fixed = [DESIGNS.index(design) for design in POLICIES.values()]

    def by_policy(table):
        planner = np.take_along_axis(table, best[..., None], -1)[..., 0]
        columns = [planner, *(table[..., i] for i in fixed)]
        return np.stack([column.mean(-1) for column in columns])

    chosen = (best[..., None] == np.arange(len(DESIGNS))).mean(2)
    return Outcome(*(by_policy(table) for table in results), by_policy(n), chosen)


def jackknife(panel: Panel, halves: Divisions):
    """95% limits for the error ratio and for the human error difference.

    Leaves out one question at a time and repeats planning and testing. The difference is
    each policy minus more questions. A bootstrap over questions was planned at first, but
    its copies add noise inside the squared errors and its limits missed the truth.
    """
    size = len(panel.columns)
    runs = [judge(panel, halves, np.arange(size) != q) for q in range(size)]
    full, limits = judge(panel, halves), []
    for value, left_out in (
        (np.log(full.ratio), np.log([r.ratio for r in runs])),
        (full.human - full.human[1], np.array([r.human - r.human[1] for r in runs])),
    ):
        spread = ((left_out - left_out.mean(0)) ** 2).sum(0)
        margin = _t_quantile(size - 1) * np.sqrt((size - 1) / size * spread)
        limits.append(np.stack([value - margin, value + margin]))
    return np.exp(limits[0]), limits[1]


def reading_saving(split: float, check: float, split_cost: float, check_cost: float):
    """Cheapest sampled design as quiet as one split with probabilities read directly.

    Returns splits, checks and the share of its cost saved. Reading a probability is priced
    as one check.
    """
    if min(split, check, check_cost) <= 0 or split_cost < 0:
        raise ValueError("needs noise from both steps and a positive check price")
    options = []
    for k in range(2, 201):
        m = max(1, ceil(check / (split * (k - 1)) - 1e-9))
        options.append((k * (split_cost + m * check_cost), k, m))
    total, k, m = min(options)
    return k, m, 1 - (split_cost + check_cost) / total
