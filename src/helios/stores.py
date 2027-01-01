"""Shared state that lives outside sessions, and in-memory versions for one process.

Sessions have a single writer. Everything here may be written by anyone at any time.
"""

from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Protocol

from helios.contracts import Command


@dataclass(frozen=True)
class RunRef:
    app_name: str
    user_id: str
    session_id: str


class CancelSignals(Protocol):
    async def request(self, run_id: str, *, actor: str) -> None: ...

    async def requested_by(self, run_id: str) -> str | None:
        """Return who asked for the cancel, or None."""
        ...


class QuotaStore(Protocol):
    async def add(
        self, tenant: str, day: str, *, tokens: int, cost_usd: float
    ) -> tuple[int, float]:
        """Add usage atomically and return the tenant's totals for that day."""
        ...


class RunIndex(Protocol):
    """Runs that should have a live owner. A hint for the sweeper: the session is the truth."""

    async def touch(self, ref: RunRef, expires_at: float) -> None: ...

    async def remove(self, ref: RunRef) -> None: ...

    async def claim_expired(self, *, now: float, until: float, limit: int) -> list[RunRef]:
        """Take expired entries. Each entry goes to one caller, which holds it until ``until``."""
        ...


@dataclass(frozen=True)
class Job:
    id: str
    user_id: str
    session_id: str
    command: Command
    message: str | None = None
    deliveries: int = 0


class JobQueue(Protocol):
    """At-least-once delivery. A job whose worker dies is delivered again."""

    async def put(self, job: Job) -> None: ...

    async def claim(self, *, now: float, until: float) -> Job | None: ...

    async def extend(self, job: Job, until: float) -> bool:
        """Keep a claim. Return False if the job has been given to another worker."""
        ...

    async def release(self, job: Job, *, available_at: float) -> None: ...

    async def finish(self, job: Job, *, error: str = "") -> None: ...


class MemoryCancelSignals:
    def __init__(self) -> None:
        self._requests: dict[str, str] = {}

    async def request(self, run_id: str, *, actor: str) -> None:
        self._requests.setdefault(run_id, actor)

    async def requested_by(self, run_id: str) -> str | None:
        return self._requests.get(run_id)


class MemoryQuotaStore:
    def __init__(self) -> None:
        self._totals: defaultdict[tuple[str, str], tuple[int, float]] = defaultdict(lambda: (0, 0))

    async def add(
        self, tenant: str, day: str, *, tokens: int, cost_usd: float
    ) -> tuple[int, float]:
        old_tokens, old_cost = self._totals[tenant, day]
        self._totals[tenant, day] = (old_tokens + tokens, old_cost + cost_usd)
        return self._totals[tenant, day]


class MemoryRunIndex:
    def __init__(self) -> None:
        self._runs: dict[RunRef, float] = {}

    async def touch(self, ref: RunRef, expires_at: float) -> None:
        self._runs[ref] = expires_at

    async def remove(self, ref: RunRef) -> None:
        self._runs.pop(ref, None)

    async def claim_expired(self, *, now: float, until: float, limit: int) -> list[RunRef]:
        found = [ref for ref, expires_at in self._runs.items() if expires_at <= now][:limit]
        self._runs.update(dict.fromkeys(found, until))
        return found


@dataclass
class _Entry:
    job: Job
    available_at: float = 0.0
    done: bool = False


@dataclass
class MemoryJobQueue:
    entries: dict[str, _Entry] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)

    async def put(self, job: Job) -> None:
        self.entries.setdefault(job.id, _Entry(job))

    async def claim(self, *, now: float, until: float) -> Job | None:
        for entry in self.entries.values():
            if not entry.done and entry.available_at <= now:
                entry.job = replace(entry.job, deliveries=entry.job.deliveries + 1)
                entry.available_at = until
                return entry.job
        return None

    def _is_current(self, job: Job) -> bool:
        entry = self.entries[job.id]
        return not entry.done and entry.job.deliveries == job.deliveries

    async def extend(self, job: Job, until: float) -> bool:
        if not self._is_current(job):
            return False
        self.entries[job.id].available_at = until
        return True

    async def release(self, job: Job, *, available_at: float) -> None:
        if self._is_current(job):
            self.entries[job.id].available_at = available_at

    async def finish(self, job: Job, *, error: str = "") -> None:
        if self._is_current(job):
            self.entries[job.id].done = True
            if error:
                self.errors[job.id] = error
