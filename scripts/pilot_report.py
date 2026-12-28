"""Summarize the pilot. Prints totals only, no dataset text. Uses no human labels."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from claimvariance.components import from_probabilities, score_moments
from claimvariance.primary import noise_ratio

RUN = Path.home() / "local-data" / "runs" / "claimvariance" / "pilot"
STUDY_ANSWERS = 408


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    folder = parser.parse_args().run
    calls, rows = (
        [json.loads(line) for line in (folder / name).read_bytes().splitlines()]
        for name in ("calls.jsonl", "scores.jsonl")
    )

    kinds = defaultdict(list)
    for call in calls:
        kinds[call["kind"]].append(call)
    good = {kind: [c for c in group if "error" not in c] for kind, group in kinds.items()}
    for kind, group in kinds.items():
        print(f"{kind} calls: {len(group)}, crashed: {len(group) - len(good[kind])}")
    print(f"splits retried: {sum(c['attempt'] > 0 for c in kinds['split'])}")
    print(f"splits cut off: {sum(not c['finished'] for c in good['split'])}")
    mass = np.array([c["mass"] for c in good["check"]])
    print(f"probability on Yes and No: mean {mass.mean():.4f}, lowest {mass.min():.4f}")

    seconds = 0.0
    for method in ("small", "self_contained", "sentence"):
        by_answer = defaultdict(list)
        for row in rows:
            if row["method"] == method and row["support"] is not None:
                by_answer[row["answer"]].append(row)
        group = [r for answer in by_answer.values() for r in answer]
        status = Counter(s for r in group for s in r["status"])
        total = sum(status.values())
        moments = [[score_moments(r["support"]) for r in a] for a in by_answer.values()]
        mean, check = np.moveaxis(np.array(moments), -1, 0)
        per_answer = np.mean([r["split_seconds"] + r["check_seconds"] for r in group])
        seconds += per_answer * mean.shape[1] * STUDY_ANSWERS
        print(f"\n{method}: {len(by_answer)} answers, {mean.shape[1]} splits each")
        print("  sentences: " + ", ".join(f"{k} {n / total:.1%}" for k, n in status.items()))
        print(f"  mean score {mean.mean():.3f}, checking noise SD {check.mean() ** 0.5:.3f}")
        if method == "sentence":
            continue
        parts = from_probabilities(mean, check)
        moved = np.mean(np.ptp(mean, axis=1) > 0.01)
        print(f"  claims per answer {np.mean([r['claims'] for r in group]):.1f}")
        print(f"  splitting noise SD {parts.split**0.5:.3f}, share {parts.split_share:.0%}")
        print(f"  answers whose score moves by over 0.01: {moved:.0%}")
        for unit in ("tokens", "seconds"):
            price = np.mean([r[f"split_{unit}"] for r in group]) / np.mean(
                [r[f"check_{unit}"] for r in group]
            )
            ratio = noise_ratio(parts.split, parts.check, price)
            print(
                f"  cost ratio in {unit} {price:.2f}, re-split over re-check noise {ratio:.2f}"
            )
    print(f"\nProjected main run, before reuse of repeated claims: {seconds / 3600:.1f} hours")


if __name__ == "__main__":
    main()
