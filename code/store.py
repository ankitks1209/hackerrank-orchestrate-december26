"""Durable run state: append-only journals and atomically published artifacts.

Journals (`attempts.jsonl`, `quota.jsonl`) take one complete, newline-terminated
JSON record per write, flushed and fsynced before the caller continues. On
open, a torn final line is copied aside and truncated. A malformed earlier line
stops the run. Artifacts (results, cases, verdicts, manifest, CSV) are written
to a temporary file in the destination directory, fsynced, moved into place
with `os.replace`, and the directory is fsynced. Readers see either the old
complete file or the new one.
"""

import json
import os
import time
from pathlib import Path
from typing import Callable

JOURNALS = ("attempts.jsonl", "quota.jsonl")
DIRECTORIES = ("results", "cases", "verdicts")


class JournalCorrupt(RuntimeError):
    """A journal line before the last one is not valid JSON."""


class DurabilityError(RuntimeError):
    """A required write or sync failed; dispatch and publication must stop."""


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_bytes(target: Path, data: bytes, fault: Callable | None = None) -> None:
    target = Path(target)
    created = not target.parent.exists()
    target.parent.mkdir(parents=True, exist_ok=True)
    if created:
        _fsync_directory(target.parent.parent)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    try:
        with open(temporary, "xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if fault is not None:
            fault("before_replace")
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    _fsync_directory(target.parent)


def atomic_write_json(target: Path, value, fault: Callable | None = None) -> None:
    data = (json.dumps(value, ensure_ascii=True, sort_keys=True, indent=1) + "\n").encode("ascii")
    atomic_write_bytes(target, data, fault)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _repair(journal: Path) -> list[dict]:
    """Return the journal's records after setting aside a torn final line."""
    if not journal.exists():
        return []
    data = journal.read_bytes()
    complete, newline, torn = data.rpartition(b"\n")
    if torn:
        aside = journal.with_name(f"{journal.name}.torn-{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}")
        atomic_write_bytes(aside, torn)
        with open(journal, "rb+") as handle:
            handle.truncate(len(complete) + len(newline))
            handle.flush()
            os.fsync(handle.fileno())
        data = journal.read_bytes()
    records = []
    for number, line in enumerate(data.splitlines(), 1):
        try:
            records.append(json.loads(line))
        except ValueError:
            raise JournalCorrupt(f"{journal.name} line {number} is not valid JSON") from None
    return records


class RunStore:
    """Files of one run directory. Single writer per run directory."""

    def __init__(self, run_dir: Path, attempts: list[dict], quota: list[dict]):
        self.run_dir = Path(run_dir)
        self._attempt_events = attempts
        self.quota_events = quota

    @classmethod
    def open(cls, run_dir: Path) -> "RunStore":
        run_dir = Path(run_dir)
        created = not run_dir.exists()
        run_dir.mkdir(parents=True, exist_ok=True)
        if created:
            _fsync_directory(run_dir.parent)
        for name in DIRECTORIES:
            (run_dir / name).mkdir(exist_ok=True)
        _fsync_directory(run_dir)
        attempts, quota = (_repair(run_dir / name) for name in JOURNALS)
        return cls(run_dir, attempts, quota)

    def _append(self, name: str, record: dict) -> None:
        line = (json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        path = self.run_dir / name
        created = not path.exists()
        with open(path, "ab") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        if created:
            _fsync_directory(self.run_dir)

    def append_attempt_event(self, record: dict) -> None:
        self._append("attempts.jsonl", record)
        self._attempt_events.append(record)

    def append_quota_event(self, record: dict) -> None:
        self._append("quota.jsonl", record)
        self.quota_events.append(record)

    def read_attempt_events(self) -> list[dict]:
        return list(self._attempt_events)

    def path(self, *parts: str) -> Path:
        return self.run_dir.joinpath(*parts)
