import asyncio
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import pytest

from helios import leases
from helios.contracts import Command
from helios.leases import Lease, hold, is_live, read_lease
from helios.sqlstores import SqlJobQueue, SqlStores
from helios.stores import (
    Job,
    JobQueue,
    MemoryCancelSignals,
    MemoryJobQueue,
    MemoryQuotaStore,
    MemoryRunIndex,
    RunRef,
)

# Set HELIOS_TEST_POSTGRES_URL to run the same tests on Postgres.
_POSTGRES = os.environ.get("HELIOS_TEST_POSTGRES_URL")
_KINDS = ["memory", "sqlite", *(["postgres"] if _POSTGRES else [])]


@asynccontextmanager
async def _sql(kind: str, tmp_path: Path) -> AsyncIterator[SqlStores]:
    url = f"sqlite+aiosqlite:///{tmp_path / 'stores.db'}" if kind == "sqlite" else str(_POSTGRES)
    async with SqlStores(url) as stores:
        yield stores


@pytest.fixture(params=_KINDS)
def kind(request: pytest.FixtureRequest) -> str:
    return str(request.param)


async def test_first_cancel_request_is_kept(kind: str, tmp_path: Path) -> None:
    async def check(signals: MemoryCancelSignals | SqlStores) -> None:
        run_id = uuid4().hex
        assert await signals.requested_by(run_id) is None
        await signals.request(run_id, actor="alice")
        await signals.request(run_id, actor="bob")
        assert await signals.requested_by(run_id) == "alice"

    if kind == "memory":
        await check(MemoryCancelSignals())
    else:
        async with _sql(kind, tmp_path) as stores:
            await check(stores)


async def test_usage_is_added_atomically(kind: str, tmp_path: Path) -> None:
    async def check(quota: MemoryQuotaStore | SqlStores) -> None:
        tenant = uuid4().hex
        await asyncio.gather(
            *(quota.add(tenant, "2030-01-01", tokens=10, cost_usd=0.5) for _ in range(10))
        )
        assert await quota.add(tenant, "2030-01-01", tokens=0, cost_usd=0) == (100, 5.0)
        assert await quota.add(tenant, "2030-01-02", tokens=3, cost_usd=0) == (3, 0)

    if kind == "memory":
        await check(MemoryQuotaStore())
    else:
        async with _sql(kind, tmp_path) as stores:
            await check(stores)


async def test_an_expired_run_goes_to_one_sweeper(kind: str, tmp_path: Path) -> None:
    async def check(index: MemoryRunIndex | SqlStores) -> None:
        app = uuid4().hex
        late, live, gone = (RunRef(app, "user", name) for name in ("late", "live", "gone"))
        await index.touch(late, 50)
        await index.touch(late, 10)
        await index.touch(live, 200)
        await index.touch(gone, 10)
        await index.remove(gone)

        found = await asyncio.gather(
            *(index.claim_expired(now=100, until=150, limit=100) for _ in range(4))
        )
        assert [ref for refs in found for ref in refs if ref.app_name == app] == [late]
        again = await index.claim_expired(now=160, until=300, limit=100)
        assert [ref for ref in again if ref.app_name == app] == [late]
        await index.remove(late)
        await index.remove(live)

    if kind == "memory":
        await check(MemoryRunIndex())
    else:
        async with _sql(kind, tmp_path) as stores:
            await check(stores)


async def test_queue_delivers_each_job_to_one_worker_at_a_time(kind: str, tmp_path: Path) -> None:
    async def check(queue: JobQueue) -> None:
        now = time.time() + 1
        job = Job(uuid4().hex, "user", "session", Command(kind="start", actor="a"), "the goal")
        await queue.put(job)
        await queue.put(job)

        claims = await asyncio.gather(*(queue.claim(now=now, until=now + 10) for _ in range(4)))
        (first,) = [item for item in claims if item is not None]
        assert (first.id, first.command, first.message) == (job.id, job.command, "the goal")
        assert first.deliveries == 1
        assert await queue.extend(first, now + 20)
        assert await queue.claim(now=now + 15, until=now + 30) is None

        second = await queue.claim(now=now + 20, until=now + 40)
        assert second is not None and second.deliveries == 2
        # The first worker came back from the dead. It no longer has a say.
        assert not await queue.extend(first, now + 99)
        await queue.release(first, available_at=0)
        await queue.finish(first)
        assert await queue.claim(now=now + 30, until=now + 50) is None

        await queue.release(second, available_at=now + 31)
        third = await queue.claim(now=now + 31, until=now + 50)
        assert third is not None and third.deliveries == 3
        await queue.finish(third, error="failed")
        assert await queue.claim(now=now + 1000, until=now + 1001) is None

    if kind == "memory":
        await check(MemoryJobQueue())
    else:
        async with _sql(kind, tmp_path) as stores:
            await check(SqlJobQueue(stores))


async def test_replicas_can_create_the_tables_together(kind: str, tmp_path: Path) -> None:
    if kind != "postgres":
        pytest.skip("only a server has concurrent replicas")
    stores = [SqlStores(str(_POSTGRES)) for _ in range(5)]
    try:
        await asyncio.gather(*(item.prepare() for item in stores))
    finally:
        for item in stores:
            await item.engine.dispose()


async def test_purge_removes_only_old_finished_work(tmp_path: Path) -> None:
    async with _sql("sqlite", tmp_path) as stores:
        queue = SqlJobQueue(stores)
        for name in ("open", "done"):
            await queue.put(Job(name, "u", "s", Command(kind="resume")))
        claimed = await queue.claim(now=time.time() + 1, until=0)
        assert claimed is not None
        await queue.finish(claimed)
        await stores.request("run", actor="a")

        await stores.purge(before=0)
        assert await stores.requested_by("run") == "a"
        await stores.purge(before=time.time() + 1)
        assert await stores.requested_by("run") is None
        left = await queue.claim(now=time.time() + 1, until=0)
        assert left is not None and left.id != claimed.id


def test_unsupported_database_is_refused() -> None:
    with pytest.raises(ValueError, match="Postgres and SQLite"):
        SqlStores("mysql+aiomysql://localhost/db")


def test_lease_liveness(monkeypatch: pytest.MonkeyPatch) -> None:
    with hold() as owner:
        mine = Lease(owner=owner, expires_at=100)
        assert is_live(mine, 99) and not is_live(mine, 100)
    assert not is_live(mine, 99), "the invocation has ended, so its lease is free at once"
    monkeypatch.setattr(leases, "_BOOT", "another-process")
    assert is_live(mine, 99), "nobody else can know that the owner has gone"
    assert not is_live(None, 0)
    assert read_lease({}) is None
    assert read_lease({"harness:lease": mine.model_dump()}) == mine
