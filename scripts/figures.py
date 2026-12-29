"""Draw the report figures from the saved run and the published results.

Matplotlib is not a project dependency, because the lock file is frozen. Run with
`uv run --no-sync --with matplotlib python scripts/figures.py`.
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze_labels import LOCAL, load_scores

from claimvariance.components import score_moments
from claimvariance.data import load_answers
from claimvariance.primary import _t_quantile, noise_ratio
from claimvariance.protocol import ROOT

BLUE, ORANGE, INK, SOFT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
NAMES = {
    "small": "Small claims",
    "self_contained": "Self-contained",
    "sentence": "Whole sentences",
}
OUT = ROOT / "docs" / "figures"
NUMBER = r"(-?\d+\.\d+)"
plt.rcParams.update(
    {
        "font.family": ["Helvetica Neue", "Arial", "sans-serif"],
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": SOFT,
        "xtick.color": SOFT,
        "ytick.color": INK,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 200,
    }
)


def title(fig, main, sub):
    height = fig.get_figheight()
    fig.text(0.02, 1 - 0.16 / height, main, size=14, weight="bold", va="top")
    fig.text(0.02, 1 - 0.5 / height, sub, size=10.5, color=SOFT, va="top")


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print(f"Wrote {OUT / name}")


def cost_curve(questions, scores):
    """Primary comparison across every price of a split."""
    parts = []
    for question in questions:
        rows = [list(scores[a.id].values()) for a in question.answers]
        moments = np.array([[score_moments(r["support"]) for r in line] for line in rows])
        costs = [
            np.mean([r[f"{step}_{unit}"] for line in rows for r in line])
            for unit in ("tokens", "seconds")
            for step in ("split", "check")
        ]
        parts.append([moments[..., 0].var(1, ddof=1).mean(), moments[..., 1].mean(), *costs])
    parts, n = np.array(parts), len(parts)
    left_out = (parts.sum(0) - parts) / (n - 1)

    def limits(at_all, each):
        value, runs = np.log(at_all), np.log(each)
        error = np.sqrt((n - 1) / n * ((runs - runs.mean(0)) ** 2).sum(0))
        margin = _t_quantile(n - 1) * error
        return np.exp([value - margin, value, value + margin])

    price = np.geomspace(0.1, 12, 400)
    d, v = parts[:, 0].mean(), parts[:, 1].mean()
    low, middle, high = limits(
        noise_ratio(d, v, price), noise_ratio(left_out[:, :1], left_out[:, 1:2], price)
    )
    fig, ax = plt.subplots(figsize=(8, 4.8))
    fig.subplots_adjust(left=0.1, right=0.97, top=0.8, bottom=0.14)
    ax.axhline(1, color=SOFT, lw=1)
    ax.fill_between(price, low, high, color=BLUE, alpha=0.14, lw=0)
    ax.plot(price, middle, color=BLUE, lw=2)
    for name, at, shift, side in (
        ("Tokens", 2, (12, -20), "left"),
        ("Measured time\non one laptop", 4, (-12, 14), "right"),
    ):
        x = parts[:, at].mean() / parts[:, at + 1].mean()
        a, b, c = limits(
            noise_ratio(d, v, x),
            noise_ratio(left_out[:, 0], left_out[:, 1], left_out[:, at] / left_out[:, at + 1]),
        )
        print(f"{name.split()[0]}: {b:.3f} ({a:.3f} to {c:.3f}) at {x:.2f}")
        ax.plot([x, x], [a, c], color=INK, lw=2, zorder=3)
        ax.plot(x, b, "o", ms=9, color=INK, mec="white", mew=2, zorder=4)
        ax.annotate(f"{name}: {b:.2f}", (x, b), shift, textcoords="offset points", ha=side)
    ax.set(xscale="log", yscale="log", xlim=(0.1, 12), ylim=(0.68, 2.25))
    ax.set_xticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    ax.set_yticks([0.7, 0.8, 1, 1.25, 1.5, 2], ["0.7", "0.8", "1", "1.25", "1.5", "2"])
    ax.minorticks_off()
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.text(0.105, 1.03, "Checking again is better", color=SOFT, size=10, va="bottom")
    ax.text(11.4, 0.97, "Splitting again is better", color=SOFT, size=10, va="top", ha="right")
    ax.set_xlabel("Cost of one split, in checking passes")
    ax.set_ylabel("Noise ratio, split again over check again")
    title(
        fig,
        "The better way to spend a second pass depends on cost",
        "Small claims, 68 questions. Shading and bars show 95% intervals.",
    )
    save(fig, "cost.png")


def agreement(text):
    """Balanced accuracy beside the measure that ignores strictness."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True)
    fig.subplots_adjust(left=0.18, right=0.97, top=0.68, bottom=0.17, wspace=0.12)
    for ax, measure, name in (
        (axes[0], "balanced accuracy", "Balanced accuracy"),
        (axes[1], "ranking", "Ranking, ignores strictness"),
    ):
        for row, method in enumerate(NAMES):
            block = text.split(f"  {method}: ", 1)[1]
            found = re.search(rf"{measure} {NUMBER} \({NUMBER} to {NUMBER}\)", block)
            value, low, high = map(float, found.groups())
            ax.plot([low, high], [row, row], color=BLUE, lw=2)
            ax.plot(value, row, "o", ms=9, color=BLUE, mec="white", mew=2)
            ax.annotate(
                f"{value:.2f}", (value, row), (0, 9), textcoords="offset points", ha="center"
            )
        ax.set(xlim=(0.5, 0.85), ylim=(2.5, -0.6))
        ax.set_xticks([0.5, 0.6, 0.7, 0.8], ["0.5\nchance", "0.6", "0.7", "0.8"])
        ax.set_yticks(range(3), NAMES.values())
        ax.set_title(name, size=11, loc="left", color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
    title(
        fig,
        "Small claims agree with people a little better than whole sentences",
        "The gap is smaller on a measure that ignores how strict a method is. Bars show 95% intervals.",
    )
    save(fig, "agreement.png")


def errors(text):
    """Consistent error beside rerun noise, for the gap between two systems."""
    rows = []
    for method, design, label in (
        ("small", "one pass", "Small claims, one pass"),
        ("small", "re-check, tokens", "Small claims, check again"),
        ("small", "re-split", "Small claims, split again"),
        ("self_contained", "one pass", "Self-contained, one pass"),
        ("sentence", "one pass", "Whole sentences, one pass"),
    ):
        block = text.split(f"\n{method}: 15 system pairs", 1)[1]
        found = re.search(rf"  {design}: .*? = bias {NUMBER} \+ rerun noise {NUMBER}", block)
        rows.append((label, *(1000 * float(x) for x in found.groups())))
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.subplots_adjust(left=0.27, right=0.95, top=0.72, bottom=0.15)
    place = [0, 1, 2, 3.4, 4.4]
    for y, (_, bias, noise) in zip(place, rows, strict=True):
        ax.barh(y, bias, 0.56, color=BLUE, edgecolor="white", lw=1.5)
        ax.barh(y, noise, 0.56, left=bias, color=ORANGE, edgecolor="white", lw=1.5)
        ax.text(
            bias + noise + 0.05,
            y,
            f"{bias / (bias + noise):.0%} consistent",
            va="center",
            size=10,
        )
    ax.set_yticks(place, [r[0] for r in rows])
    ax.set(xlim=(0, 4.7), ylim=(4.9, -0.5))
    ax.set_xlabel("Average squared error against the human gap (× 0.001)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    keys = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)]
    ax.legend(
        keys, ["Consistent error", "Rerun noise"], frameon=False, ncols=2,
        loc="lower left", bbox_to_anchor=(-0.01, 1.0), handlelength=1, handleheight=1,
    )  # fmt: skip
    title(
        fig,
        "Most of the error in comparing systems is consistent",
        "Extra passes only shrink the orange part. 15 pairs of systems. Second passes use equal tokens.",
    )
    save(fig, "errors.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = LOCAL / "datasets" / "claimvariance" / "ragtruth-plus-plus"
    parser.add_argument("--data", type=Path, default=data)
    parser.add_argument("--run", type=Path, default=LOCAL / "runs" / "claimvariance" / "main")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    text = (ROOT / "experiments" / "results" / "labels.txt").read_text()
    text = text.split("WITHOUT INCORRECT REFUSALS")[0]
    cost_curve(load_answers(args.data), load_scores(args.run / "scores.jsonl")["small"])
    agreement(text)
    errors(text)


if __name__ == "__main__":
    main()
