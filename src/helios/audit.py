"""Append-only audit trail in which each record carries the hash of the one before it."""

import asyncio
import fcntl
import json
import os
from datetime import UTC, datetime
from hashlib import sha256
from io import BufferedRandom
from pathlib import Path
from typing import Any, Protocol

from pydantic import Field

from helios.contracts import Record

GENESIS = "0" * 64


class AuditEntry(Record):
    event: str
    run_id: str | None
    user_id: str
    session_id: str
    tenant_id: str | None = None
    actor: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class AuditSink(Protocol):
    async def emit(self, entry: AuditEntry) -> None:
        """Store the entry durably, or raise. The run does not go on until this returns."""
        ...


class AuditChainError(ValueError):
    """The log was edited, reordered or cut in the middle."""


def _digest(record: dict[str, Any]) -> str:
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(text.encode("utf-8")).hexdigest()


def _last_line(file: BufferedRandom) -> bytes:
    end = file.seek(0, os.SEEK_END)
    tail = b""
    while end > 0 and tail.count(b"\n") < 2:
        start = max(0, end - 8192)
        file.seek(start)
        tail = file.read(end - start) + tail
        end = start
    lines = tail.splitlines()
    return lines[-1] if lines else b""


class JsonlAuditSink:
    """One JSON record per line. A file lock keeps the chain intact across processes on a host."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    async def emit(self, entry: AuditEntry) -> None:
        # Shielded: a cancelled run must not leave half a line behind.
        await asyncio.shield(asyncio.to_thread(self._append, entry))

    def _append(self, entry: AuditEntry) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self._path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(descriptor, "r+b") as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            last = _last_line(file)
            previous: dict[str, Any] = json.loads(last) if last else {"seq": 0, "sha256": GENESIS}
            record = {
                "seq": previous["seq"] + 1,
                "at": datetime.now(UTC).isoformat(),
                **entry.model_dump(mode="json"),
                "prev_sha256": previous["sha256"],
            }
            record["sha256"] = _digest(record)
            file.write(json.dumps(record, ensure_ascii=False).encode("utf-8") + b"\n")
            file.flush()
            os.fsync(file.fileno())


def verify_audit_log(path: str | Path) -> tuple[int, str]:
    """Return the record count and the last hash. Raise ``AuditChainError`` at the first break.

    Cutting records off the end leaves a valid chain. Store the returned hash elsewhere to catch it.
    """
    expected_seq, previous = 0, GENESIS
    with Path(path).open(encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            try:
                record = json.loads(line)
                digest = record.pop("sha256")
                intact = (
                    record["seq"] == expected_seq + 1
                    and record["prev_sha256"] == previous
                    and digest == _digest(record)
                )
            except (ValueError, KeyError, TypeError, AttributeError):
                intact = False
            if not intact:
                raise AuditChainError(f"audit chain is broken at line {number}")
            expected_seq, previous = expected_seq + 1, digest
    return expected_seq, previous
