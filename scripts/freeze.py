"""Record hashes of everything that decides the result. Run once, after review."""

import argparse
import json
from datetime import date
from pathlib import Path

from claimvariance.mlx_model import MLXModel
from claimvariance.protocol import LOCK, ROOT, fingerprints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local snapshot folder")
    args = parser.parse_args()
    path = ROOT / LOCK
    if path.exists():
        raise SystemExit("Already frozen. Record any change in docs/PLAN.md before refreezing.")
    lock = {
        "frozen": date.today().isoformat(),
        "model": MLXModel(args.model).name,
        "files": fingerprints(),
    }
    path.write_text(json.dumps(lock, indent=2) + "\n")
    print(f"Froze {len(lock['files'])} files for {lock['model']}")


if __name__ == "__main__":
    main()
