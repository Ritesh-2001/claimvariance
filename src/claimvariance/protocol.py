"""Freeze the study, and refuse to run it if anything frozen has changed."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parents[2]
LOCK = "docs/protocol.lock.json"
FROZEN = (
    "docs/METHODOLOGY.md",
    "docs/data.sha256",
    "experiments/configs/design.toml",
    "scripts/analyze_primary.py",
    "scripts/run_main.py",
    "src/claimvariance/components.py",
    "src/claimvariance/data.py",
    "src/claimvariance/evaluator.py",
    "src/claimvariance/labels.py",
    "src/claimvariance/mlx_model.py",
    "src/claimvariance/primary.py",
    "src/claimvariance/prompts.py",
    "src/claimvariance/runner.py",
    "src/claimvariance/sentences.py",
    "src/claimvariance/store.py",
    "uv.lock",
)


def fingerprints(root: Path = ROOT) -> dict[str, str]:
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in FROZEN}


def verify(root: Path = ROOT) -> dict:
    """Return the lock, or stop and name what changed."""
    path = root / LOCK
    if not path.exists():
        raise SystemExit("The study is not frozen yet. Run scripts/freeze.py after review.")
    lock = json.loads(path.read_text())
    now = fingerprints(root)
    changed = [n for n in {*now, *lock["files"]} if now.get(n) != lock["files"].get(n)]
    if changed:
        raise SystemExit("Changed since the freeze: " + ", ".join(sorted(changed)))
    return lock


def verify_data(folder: Path, root: Path = ROOT) -> None:
    for line in (root / "docs" / "data.sha256").read_text().splitlines():
        expected, name = line.split()
        if hashlib.sha256((Path(folder) / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{name} differs from the recorded copy")
