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
# The comparison with human labels has its own lock, made before any label is opened.
LABEL_LOCK = "docs/labels.lock.json"
LABEL_FROZEN = (
    "docs/AMENDMENTS.md",
    "docs/BUDGET.md",
    "docs/LABELS.md",
    LOCK,
    "scripts/analyze_budget.py",
    "scripts/analyze_labels.py",
    "src/claimvariance/agreement.py",
    "src/claimvariance/budget.py",
)


def fingerprints(root: Path = ROOT, names: tuple[str, ...] = FROZEN) -> dict[str, str]:
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def verify(root: Path = ROOT, lock: str = LOCK, names: tuple[str, ...] = FROZEN) -> dict:
    """Return the lock, or stop and name what changed."""
    path = root / lock
    if not path.exists():
        raise SystemExit(f"{lock} is missing, so this step is not frozen yet. Review first.")
    saved = json.loads(path.read_text())
    now = fingerprints(root, names)
    changed = [n for n in {*now, *saved["files"]} if now.get(n) != saved["files"].get(n)]
    if changed:
        raise SystemExit("Changed since the freeze: " + ", ".join(sorted(changed)))
    return saved


def verify_data(folder: Path, root: Path = ROOT) -> None:
    for line in (root / "docs" / "data.sha256").read_text().splitlines():
        expected, name = line.split()
        if hashlib.sha256((Path(folder) / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{name} differs from the recorded copy")


def verify_labels(run: Path, root: Path = ROOT) -> None:
    """Check both locks and the saved scores before any human label is read."""
    verify(root)
    saved = verify(root, LABEL_LOCK, LABEL_FROZEN)
    if hashlib.sha256((Path(run) / "scores.jsonl").read_bytes()).hexdigest() != saved["scores"]:
        raise SystemExit("scores.jsonl differs from the locked main run")
