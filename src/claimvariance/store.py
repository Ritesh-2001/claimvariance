"""Save every model call, so an interrupted run can resume. Keep these files outside Git."""

import hashlib
import json
import os
from pathlib import Path


def request_key(**request) -> str:
    """Same request, same key. Include everything that can change the reply."""
    text = json.dumps(request, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


class RunStore:
    """One JSON record per line, written to disk before the call counts as done.

    Use one process per file. Nothing already saved is ever rewritten.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, dict] = {}
        saved = self.path.read_bytes() if self.path.exists() else b""
        whole = saved[: saved.rfind(b"\n") + 1]
        for number, line in enumerate(whole.splitlines(), 1):
            try:
                record = json.loads(line)
                key = record["key"]
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{self.path.name} line {number} is damaged") from error
            if key in self._records:
                raise ValueError(f"{self.path.name} line {number} repeats a call")
            self._records[key] = record
        self._file = open(self.path, "ab")  # noqa: SIM115 (closed by close)
        if len(whole) < len(saved):
            # The last write was cut off mid-line, so that call never finished.
            self._file.truncate(len(whole))

    def __len__(self) -> int:
        return len(self._records)

    def get(self, key: str) -> dict | None:
        return self._records.get(key)

    def put(self, key: str, record: dict) -> dict:
        if key in self._records:
            raise ValueError("this call is already saved")
        full = {"key": key, **record}
        line = json.dumps(full, ensure_ascii=False, allow_nan=False) + "\n"
        self._file.write(line.encode())
        self._file.flush()
        os.fsync(self._file.fileno())
        self._records[key] = full
        return full

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
