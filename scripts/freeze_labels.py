"""Lock the comparison with human labels. Run once, after review and before opening them."""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

from claimvariance.protocol import LABEL_FROZEN, LABEL_LOCK, ROOT, fingerprints, verify

RUN = Path.home() / "local-data" / "runs" / "claimvariance" / "main"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    verify()
    path = ROOT / LABEL_LOCK
    if path.exists():
        raise SystemExit("Already locked. Record any change in docs/PLAN.md first.")
    scores = hashlib.sha256((args.run / "scores.jsonl").read_bytes()).hexdigest()
    lock = {
        "frozen": date.today().isoformat(),
        "scores": scores,
        "files": fingerprints(names=LABEL_FROZEN),
    }
    path.write_text(json.dumps(lock, indent=2) + "\n")
    print(f"Locked {len(lock['files'])} files and the saved scores")


if __name__ == "__main__":
    main()
