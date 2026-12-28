"""Check saved verdict probabilities against the model's own sampling, on pilot prompts only.

1. Probability: compare the saved value with the model reading the whole prompt afresh.
2. Sampler: draw 2,000 tokens per prompt from that fresh distribution.
3. End to end: generate real one-token replies, each with its own seed.

Limits were set before this script was first run. Prints totals only.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from claimvariance.data import load_answers, load_pilot
from claimvariance.evaluator import Settings
from claimvariance.mlx_model import MLXModel
from claimvariance.prompts import check_prompt
from claimvariance.sentences import split_sentences
from claimvariance.store import request_key

LOCAL = Path.home() / "local-data"
SYSTEMS = ("gpt-3.5-turbo-0613", "llama-2-7b-chat")
UNCERTAIN, CERTAIN, DRAWS, REPLIES = 24, 8, 2000, 5
MAX_GAP, MAX_Z = 0.05, 3.2  # 3.2 allows for looking at 32 prompts at once


def seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:4])


def spread(items, count):
    return [items[i] for i in np.linspace(0, len(items) - 1, count).round().astype(int)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local snapshot folder")
    parser.add_argument("--run", type=Path, required=True, help="pilot run folder")
    parser.add_argument("--data", type=Path, default=LOCAL / "datasets" / "claimvariance")
    args = parser.parse_args()
    import mlx.core as mx
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    study = load_answers(args.data / "ragtruth-plus-plus")
    questions = load_pilot(args.data / "ragtruth", study, 5, SYSTEMS, 20261228)
    model, heat = MLXModel(args.model), Settings().temperature
    saved = {}
    for line in (args.run / "calls.jsonl").read_bytes().splitlines():
        call = json.loads(line)
        if call["kind"] == "check" and "margin" in call:
            saved[call["key"]] = 1 / (1 + math.exp(-call["margin"] / heat))
    found = {}
    for q in questions:
        for text in {s.text for a in q.answers for s in split_sentences(a.text)}:
            messages = check_prompt(q.evidence, q.question, text)
            key = request_key(model=model.name, kind="check", messages=messages, attempt=0)
            if key in saved:
                found[key] = (saved[key], messages)
    ordered = sorted(found.values(), key=lambda item: item[0])
    uncertain = [item for item in ordered if 0.1 < item[0] < 0.9]
    certain = [item for item in ordered if not 0.1 < item[0] < 0.9]
    picked = spread(uncertain, UNCERTAIN) + spread(certain, CERTAIN)

    sampler = make_sampler(temp=heat)
    yes, no = (label[0] for label in model._labels)
    gaps, scores, hits, expected, variance = [], [], 0, 0.0, 0.0
    for number, (value, messages) in enumerate(picked):
        ids = model._encode(model._render(messages))
        first = next(iter(stream_generate(model.model, model.tokenizer, ids, max_tokens=1)))
        logs = first.logprobs.astype(mx.float32)
        fresh = 1 / (1 + math.exp(-(logs[yes] - logs[no]).item() / heat))
        gaps.append(fresh - value)
        mx.random.seed(seed("sampler", number))
        table = mx.broadcast_to(first.logprobs[None], (DRAWS, first.logprobs.shape[-1]))
        share = (np.array(sampler(table)) == yes).mean()
        noise = math.sqrt(max(fresh * (1 - fresh), 1 / DRAWS) / DRAWS)
        scores.append((share - fresh) / noise)
        if number < UNCERTAIN:
            for draw in range(REPLIES):
                reply = model.generate(
                    messages, temperature=heat, seed=seed("reply", number, draw), max_tokens=1
                )
                hits += reply.text.strip() == "Yes"
                expected += value
                variance += value * (1 - value)
    gaps, scores = np.array(gaps), np.array(scores)
    pooled = (hits - expected) / math.sqrt(variance)
    print(f"{len(uncertain)} of {len(ordered)} sentence checks are uncertain (0.1 to 0.9)")
    for name, ok, text in (
        (
            "probability",
            abs(gaps).max() <= MAX_GAP,
            f"mean gap {gaps.mean():+.3f}, largest {abs(gaps).max():.3f}, limit {MAX_GAP}",
        ),
        (
            "sampler",
            abs(scores).max() <= MAX_Z,
            f"largest z {abs(scores).max():.2f} over {len(scores)} prompts, limit {MAX_Z}",
        ),
        (
            "end to end",
            abs(pooled) <= 1.96,
            f"{hits} Yes, expected {expected:.1f}, z {pooled:+.2f}, limit 1.96",
        ),
    ):
        print(f"{name}: {'pass' if ok else 'FAIL'}, {text}")


if __name__ == "__main__":
    main()
