"""Say which process is driving a run, so that others can tell a live run from an abandoned one.

The lease is advice. Mutual exclusion comes from the session service, which refuses a commit made
from a stale copy of the session.
"""

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any
from uuid import uuid4

from helios.contracts import Record

LEASE_KEY = "harness:lease"
_BOOT = uuid4().hex
_held: set[str] = set()


class Lease(Record):
    owner: str
    expires_at: float


def _process() -> str:
    return f"{_BOOT}-{os.getpid()}"


@contextmanager
def hold() -> Iterator[str]:
    """Name this invocation as an owner for as long as it lasts."""
    owner = f"{_process()}:{uuid4().hex}"
    _held.add(owner)
    try:
        yield owner
    finally:
        _held.discard(owner)


def read_lease(state: Mapping[str, Any]) -> Lease | None:
    raw = state.get(LEASE_KEY)
    return Lease.model_validate(raw) if raw is not None else None


def is_live(lease: Lease | None, now: float) -> bool:
    if lease is None or now >= lease.expires_at:
        return False
    # An invocation of this process that has ended left its lease behind. No need to wait for it.
    return not lease.owner.startswith(f"{_process()}:") or lease.owner in _held
