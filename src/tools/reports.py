"""Publish complete JSON reports and serialize writers of an evaluation checkpoint."""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


def write_json(path: Path, data: dict) -> None:
    """Replace a report only after its entire contents have been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", delete=False, mode="w", encoding="utf-8"
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def checkpoint_lock(path: Path):
    """The OS releases the lock when the writer exits, including after a crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(".lock")
    with lock_path.open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another evaluation is using {path}") from exc
        yield


def subset_path(path: Path, selected: set[int], available: set[int]) -> Path:
    """Keep a subset's report separate from the report covering the full set."""
    if selected == available:
        return path
    suffix = "-".join(str(number) for number in sorted(selected))
    return path.with_stem(f"{path.stem}.issues-{suffix}")
