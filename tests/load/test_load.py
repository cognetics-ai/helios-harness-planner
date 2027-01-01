"""Concurrency against a real Postgres. Needs ``-m load`` and HELIOS_TEST_POSTGRES_URL.

The user in that URL must be allowed to create databases: each test uses an empty one of its own.

HELIOS_LOAD_RUNS sets the number of runs in a wave, and HELIOS_LOAD_SECONDS how long the soak
test keeps sending waves (by default it sends one).
"""

import asyncio
import os
import signal
import sys
import time
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, aclosing
from pathlib import Path
from uuid import uuid4

import pytest
from google.adk.sessions import BaseSessionService
from sqlalchemy import make_url
from sqlalchemy import text as sql
from sqlalchemy.ext.asyncio import create_async_engine

from helios.contracts import MilestoneStatus, RunState, RunStatus
from helios.executor import QueueExecutor, QueueWorker
from helios.service import HarnessEvent, SessionBusy
from helios.stores import RunRef
from helios.sweeper import Sweeper
from tests.load.replica import USER, Replica, open_replica

_URL = os.environ.get("HELIOS_TEST_POSTGRES_URL", "")
_RUNS = int(os.environ.get("HELIOS_LOAD_RUNS", "40"))
_SECONDS = float(os.environ.get("HELIOS_LOAD_SECONDS", "0"))
_REPLICAS = 3

pytestmark = [
    pytest.mark.load,
    pytest.mark.skipif(not _URL, reason="HELIOS_TEST_POSTGRES_URL is required"),
]


@pytest.fixture(autouse=True)
def explicit(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if "load" not in str(request.config.getoption("-m")):
        pytest.skip("select the load suite explicitly with -m load")
    monkeypatch.setenv("HELIOS_ENV", "dev")


@pytest.fixture
def files(tmp_path: Path) -> str:
    return tmp_path.as_uri()


@pytest.fixture
async def url() -> AsyncIterator[str]:
    """An empty database for one test, so that nobody else takes its jobs or resumes its runs."""
    name = f"helios_load_{uuid4().hex}"
    admin = create_async_engine(_URL, isolation_level="AUTOCOMMIT")
    try:
        async with admin.connect() as connection:
            await connection.execute(sql(f"CREATE DATABASE {name}"))
        try:
            yield make_url(_URL).set(database=name).render_as_string(hide_password=False)
        finally:
            async with admin.connect() as connection:
                await connection.execute(sql(f"DROP DATABASE {name} WITH (FORCE)"))
    finally:
        await admin.dispose()


async def _start(replica: Replica, session_id: str) -> list[HarnessEvent]:
    async with aclosing(
        replica.service.start(user_id=USER, session_id=session_id, goal="Work")
    ) as events:
        return [event async for event in events]


async def _state(replica: Replica, session_id: str) -> RunState:
    state = await replica.service.state(user_id=USER, session_id=session_id)
    assert state is not None
    return state


async def _results(sessions: BaseSessionService, app_name: str, session_id: str) -> Counter[str]:
    """Count the committed result of each milestone in the stored history."""
    session = await sessions.get_session(app_name=app_name, user_id=USER, session_id=session_id)
    assert session is not None
    found = [(event.custom_metadata or {}).get("helios", {}) for event in session.events]
    return Counter(item["milestone_id"] for item in found if item.get("type") == "milestone_result")


async def _check_complete(replica: Replica, session_id: str) -> None:
    state = await _state(replica, session_id)
    assert state.status == RunStatus.SUCCEEDED, f"{session_id}: {state.failure}"
    assert {item.status for item in state.milestones.values()} == {MilestoneStatus.PASSED}
    assert [item.attempts for item in state.milestones.values()] == [1, 1, 1]
    counts = await _results(replica.storage.sessions, replica.service.app_name, session_id)
    assert counts == {"m1": 1, "m2": 1, "m3": 1}, f"{session_id}: {counts}"


async def test_no_commit_is_lost_across_replicas(url: str, files: str) -> None:
    """Queue many runs, work on them from several replicas, and check every stored history."""
    deadline = time.monotonic() + _SECONDS
    async with AsyncExitStack() as stack:
        replicas = [
            await stack.enter_async_context(open_replica(url, files)) for _ in range(_REPLICAS)
        ]
        workers = [
            QueueWorker(replica.service, replica.storage.queue)
            for replica in replicas
            for _ in range(4)
        ]
        while True:
            sessions = [uuid4().hex for _ in range(_RUNS)]
            executor = QueueExecutor(replicas[0].service, replicas[0].storage.queue)
            await asyncio.gather(
                *(executor.start(user_id=USER, session_id=s, goal="Work") for s in sessions)
            )

            async def drain(worker: QueueWorker) -> int:
                done = 0
                while await worker.run_once():
                    done += 1
                return done

            async with asyncio.timeout(120):
                done = await asyncio.gather(*(drain(worker) for worker in workers))
            assert sum(done) == _RUNS and sum(count > 0 for count in done) > 1
            await asyncio.gather(
                *(_check_complete(replicas[n % _REPLICAS], s) for n, s in enumerate(sessions))
            )
            if time.monotonic() >= deadline:
                break
        # Nothing was left behind for the sweeper.
        async with replicas[0].storage.stores.engine.connect() as connection:
            rows = await connection.execute(sql("SELECT session_id FROM helios_active_runs"))
            assert not list(rows.scalars())


async def test_one_session_has_one_owner(url: str, files: str) -> None:
    """Many replicas start the same session at once. One wins, and the others change nothing."""
    async with (
        open_replica(url, files, tool_s=0.5) as first,
        open_replica(url, files, tool_s=0.5) as second,
    ):
        for _ in range(5):
            session_id = uuid4().hex
            results = await asyncio.gather(
                *(_start((first, second)[n % 2], session_id) for n in range(10)),
                return_exceptions=True,
            )
            unexpected = [
                item
                for item in results
                if isinstance(item, BaseException) and not isinstance(item, SessionBusy)
            ]
            assert not unexpected
            finished = [item for item in results if isinstance(item, list)]
            assert len(finished) == 1 and finished[0][-1].type == "run_finished"
            await _check_complete(first, session_id)


async def test_a_killed_process_is_replaced(url: str, files: str) -> None:
    session_id = uuid4().hex
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "tests.load.replica",
        url,
        files,
        session_id,
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        assert process.stdout is not None
        async with asyncio.timeout(60):
            assert await process.stdout.readline() == b"working\n"
    finally:
        process.send_signal(signal.SIGKILL)
        await process.wait()

    async with open_replica(url, files) as replica:
        before = await _state(replica, session_id)
        assert before.status == RunStatus.EXECUTING
        ref = RunRef(replica.service.app_name, USER, session_id)
        sweeper = Sweeper(
            replica.service,
            replica.storage.stores,
            lease_ttl_s=replica.config.lease_ttl_s,
            max_parallel=50,
        )
        killed_at, resumed = time.monotonic(), []
        while ref not in resumed:
            assert time.monotonic() - killed_at < 30, "the run was never taken over"
            resumed = await sweeper.sweep()
            await asyncio.sleep(0.1)
        after = await _state(replica, session_id)
        assert after.run_id == before.run_id and after.status == RunStatus.SUCCEEDED
        counts = await _results(replica.storage.sessions, replica.service.app_name, session_id)
        assert counts == {"m1": 1, "m2": 1, "m3": 1}


async def test_cancel_reaches_other_replicas_quickly(url: str, files: str) -> None:
    async with open_replica(url, files, tool_s=60) as driver, open_replica(url, files) as other:
        sessions = [uuid4().hex for _ in range(10)]
        runs = [asyncio.create_task(_start(driver, session_id)) for session_id in sessions]
        async with asyncio.timeout(60):
            while len(driver.worked) < 2 * len(sessions):  # noqa: ASYNC110
                await asyncio.sleep(0.05)

        async def cancel(session_id: str, run: asyncio.Task[list[HarnessEvent]]) -> float:
            started = time.monotonic()
            stream = other.service.cancel(user_id=USER, session_id=session_id)
            kinds = [event.type async for event in stream]
            assert kinds == ["cancel_requested"]
            events = await asyncio.wait_for(run, 10)
            assert events[-1].data.get("cancelled")
            return time.monotonic() - started

        latencies = await asyncio.gather(*map(cancel, sessions, runs))
        print(f"cancel latency: max {max(latencies):.2f} s")
        assert max(latencies) < 3
        for session_id in sessions:
            assert (await _state(other, session_id)).status == RunStatus.FAILED


async def test_replicas_can_start_together_on_an_empty_database(url: str, files: str) -> None:
    """The first rollout: every replica tries to create the same tables."""

    async def boot() -> None:
        async with open_replica(url, files) as replica:
            session_id = uuid4().hex
            await _start(replica, session_id)
            await _check_complete(replica, session_id)

    await asyncio.gather(*(boot() for _ in range(6)))
