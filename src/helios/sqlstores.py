"""The shared stores on Postgres or SQLite, next to ADK's session tables."""

import asyncio
import time
from collections.abc import Awaitable, Callable
from types import TracebackType
from typing import Any, Self

from sqlalchemy import (
    BigInteger,
    Column,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    and_,
    delete,
    event,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from helios.contracts import Command
from helios.stores import Job, RunRef

_metadata = MetaData()
_cancels = Table(
    "helios_cancel_requests",
    _metadata,
    Column("run_id", String(64), primary_key=True),
    Column("actor", String(256), nullable=False),
    Column("requested_at", Float, nullable=False),
)
_usage = Table(
    "helios_tenant_usage",
    _metadata,
    Column("tenant", String(256), primary_key=True),
    Column("day", String(10), primary_key=True),
    Column("tokens", BigInteger, nullable=False),
    Column("cost_usd", Float, nullable=False),
)
_runs = Table(
    "helios_active_runs",
    _metadata,
    Column("app_name", String(128), primary_key=True),
    Column("user_id", String(128), primary_key=True),
    Column("session_id", String(128), primary_key=True),
    Column("expires_at", Float, nullable=False, index=True),
)
_jobs = Table(
    "helios_jobs",
    _metadata,
    Column("id", String(64), primary_key=True),
    Column("user_id", String(128), nullable=False),
    Column("session_id", String(128), nullable=False),
    Column("command", Text, nullable=False),
    Column("message", Text),
    Column("deliveries", Integer, nullable=False),
    Column("available_at", Float, nullable=False),
    Column("created_at", Float, nullable=False),
    Column("finished_at", Float),
    Column("error", Text, nullable=False),
    Index("helios_jobs_open", "finished_at", "available_at"),
)
# Serialises table creation when several replicas start together. Any constant will do.
_SCHEMA_LOCK = 748_219_663


class SqlStores:
    """Implements every protocol in ``stores`` except the queue, which is ``SqlJobQueue``."""

    def __init__(self, db_url: str) -> None:
        dialect = make_url(db_url).get_backend_name()
        if dialect not in ("postgresql", "sqlite"):
            raise ValueError(f"Helios stores support Postgres and SQLite, not {dialect}")
        self.engine: AsyncEngine = create_async_engine(db_url, pool_pre_ping=True)
        self._insert: Any = postgres_insert if dialect == "postgresql" else sqlite_insert
        self._postgres = dialect == "postgresql"
        self._ready = False
        self._setup = asyncio.Lock()
        if dialect == "sqlite":

            @event.listens_for(self.engine.sync_engine, "connect")
            def wait_for_locks(connection: Any, _record: object) -> None:
                # Sessions share this file, so a writer may have to wait for them.
                connection.execute("PRAGMA busy_timeout=10000")

    async def __aenter__(self) -> Self:
        await self.prepare()
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.engine.dispose()

    async def prepare(self, also: Callable[[], Awaitable[None]] | None = None) -> None:
        """Create missing tables. On Postgres one process at a time does this, ``also`` included."""
        async with self._setup:
            if self._ready:
                return
            async with self.engine.begin() as connection:
                if self._postgres:
                    await connection.execute(
                        text("SELECT pg_advisory_xact_lock(:key)"), {"key": _SCHEMA_LOCK}
                    )
                if also is not None:
                    await also()
                await connection.run_sync(_metadata.create_all)
            self._ready = True

    # CancelSignals

    async def request(self, run_id: str, *, actor: str) -> None:
        await self.prepare()
        async with self.engine.begin() as connection:
            await connection.execute(
                self._insert(_cancels)
                .values(run_id=run_id, actor=actor, requested_at=time.time())
                .on_conflict_do_nothing()
            )

    async def requested_by(self, run_id: str) -> str | None:
        await self.prepare()
        async with self.engine.connect() as connection:
            actor = await connection.scalar(
                select(_cancels.c.actor).where(_cancels.c.run_id == run_id)
            )
        return None if actor is None else str(actor)

    # QuotaStore

    async def add(
        self, tenant: str, day: str, *, tokens: int, cost_usd: float
    ) -> tuple[int, float]:
        await self.prepare()
        statement = self._insert(_usage).values(
            tenant=tenant, day=day, tokens=tokens, cost_usd=cost_usd
        )
        statement = statement.on_conflict_do_update(
            index_elements=["tenant", "day"],
            set_={
                "tokens": _usage.c.tokens + statement.excluded.tokens,
                "cost_usd": _usage.c.cost_usd + statement.excluded.cost_usd,
            },
        ).returning(_usage.c.tokens, _usage.c.cost_usd)
        async with self.engine.begin() as connection:
            row = (await connection.execute(statement)).one()
        return int(row.tokens), float(row.cost_usd)

    # RunIndex

    async def touch(self, ref: RunRef, expires_at: float) -> None:
        await self.prepare()
        statement = self._insert(_runs).values(
            app_name=ref.app_name,
            user_id=ref.user_id,
            session_id=ref.session_id,
            expires_at=expires_at,
        )
        async with self.engine.begin() as connection:
            await connection.execute(
                statement.on_conflict_do_update(
                    index_elements=["app_name", "user_id", "session_id"],
                    set_={"expires_at": statement.excluded.expires_at},
                )
            )

    async def remove(self, ref: RunRef) -> None:
        await self.prepare()
        async with self.engine.begin() as connection:
            await connection.execute(delete(_runs).where(self._is_run(ref)))

    @staticmethod
    def _is_run(ref: RunRef) -> Any:
        return and_(
            _runs.c.app_name == ref.app_name,
            _runs.c.user_id == ref.user_id,
            _runs.c.session_id == ref.session_id,
        )

    async def claim_expired(self, *, now: float, until: float, limit: int) -> list[RunRef]:
        await self.prepare()
        claimed = []
        async with self.engine.begin() as connection:
            rows = await connection.execute(
                select(_runs)
                .where(_runs.c.expires_at <= now)
                .order_by(_runs.c.expires_at)
                .limit(limit)
                .with_for_update(skip_locked=True)
            )
            for row in rows.all():
                ref = RunRef(row.app_name, row.user_id, row.session_id)
                result = await connection.execute(
                    update(_runs)
                    .where(self._is_run(ref), _runs.c.expires_at == row.expires_at)
                    .values(expires_at=until)
                )
                if result.rowcount:
                    claimed.append(ref)
        return claimed

    async def purge(self, *, before: float) -> None:
        """Delete finished jobs and cancel requests older than ``before``."""
        await self.prepare()
        async with self.engine.begin() as connection:
            await connection.execute(delete(_cancels).where(_cancels.c.requested_at < before))
            await connection.execute(delete(_jobs).where(_jobs.c.finished_at < before))


class SqlJobQueue:
    def __init__(self, stores: SqlStores) -> None:
        self._stores = stores

    async def put(self, job: Job) -> None:
        await self._stores.prepare()
        now = time.time()
        async with self._stores.engine.begin() as connection:
            await connection.execute(
                self._stores._insert(_jobs)
                .values(
                    id=job.id,
                    user_id=job.user_id,
                    session_id=job.session_id,
                    command=job.command.model_dump_json(),
                    message=job.message,
                    deliveries=0,
                    available_at=now,
                    created_at=now,
                    finished_at=None,
                    error="",
                )
                .on_conflict_do_nothing()
            )

    async def claim(self, *, now: float, until: float) -> Job | None:
        await self._stores.prepare()
        async with self._stores.engine.begin() as connection:
            rows = await connection.execute(
                select(_jobs)
                .where(_jobs.c.finished_at.is_(None), _jobs.c.available_at <= now)
                .order_by(_jobs.c.created_at)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            row = rows.one_or_none()
            if row is None:
                return None
            result = await connection.execute(
                update(_jobs)
                .where(_jobs.c.id == row.id, _jobs.c.deliveries == row.deliveries)
                .values(deliveries=row.deliveries + 1, available_at=until)
            )
            if not result.rowcount:
                return None
        return Job(
            id=row.id,
            user_id=row.user_id,
            session_id=row.session_id,
            command=Command.model_validate_json(row.command),
            message=row.message,
            deliveries=row.deliveries + 1,
        )

    async def _update(self, job: Job, **values: Any) -> bool:
        # The delivery count is the fencing token: a worker that lost its claim changes nothing.
        async with self._stores.engine.begin() as connection:
            result = await connection.execute(
                update(_jobs)
                .where(
                    _jobs.c.id == job.id,
                    _jobs.c.deliveries == job.deliveries,
                    _jobs.c.finished_at.is_(None),
                )
                .values(**values)
            )
        return bool(result.rowcount)

    async def extend(self, job: Job, until: float) -> bool:
        return await self._update(job, available_at=until)

    async def release(self, job: Job, *, available_at: float) -> None:
        await self._update(job, available_at=available_at)

    async def finish(self, job: Job, *, error: str = "") -> None:
        await self._update(job, finished_at=time.time(), error=error[:500])
