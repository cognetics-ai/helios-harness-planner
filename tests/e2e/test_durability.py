"""Leases, crashes, cancels, budgets and the queue, driven through the public service."""

import asyncio
import json
import os
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from pathlib import Path
from typing import Any

import pytest
from google.adk.apps import App
from google.adk.artifacts import InMemoryArtifactService
from google.adk.sessions import BaseSessionService, DatabaseSessionService, InMemorySessionService
from google.genai.types import Part

from helios import leases
from helios.config import HarnessConfig
from helios.contracts import Command, PendingAction, RunState
from helios.executor import QueueExecutor, QueueWorker
from helios.service import HarnessEvent, HarnessService, SessionBusy
from helios.stores import (
    Job,
    MemoryCancelSignals,
    MemoryJobQueue,
    MemoryQuotaStore,
    MemoryRunIndex,
    RunRef,
)
from helios.sweeper import Sweeper, delete_old_artifacts
from helios.tools.registry import Effect, ToolRegistry, ToolSpec
from tests.e2e.test_success import _finish, _milestone, _pass, _plan
from tests.support.harness import Harness
from tests.support.scripted_llm import call, text

_WHO: dict[str, Any] = {"user_id": "user", "session_id": "session"}
_FAST = HarnessConfig(lease_ttl_s=0.5, lease_heartbeat_s=0.05, cancel_poll_s=0.02)


@pytest.fixture(autouse=True)
def clear_helios_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ:
        if name.upper().startswith("HELIOS_"):
            monkeypatch.delenv(name)


class World:
    """One deployment. Each ``service`` call is a replica with its own models."""

    def __init__(self, sessions: BaseSessionService | None = None) -> None:
        self.sessions = sessions or InMemorySessionService()
        self.artifacts = InMemoryArtifactService()
        self.signals = MemoryCancelSignals()
        self.index = MemoryRunIndex()
        self.quota = MemoryQuotaStore()

    def service(self, harness: Harness) -> HarnessService:
        harness.agent.signals = self.signals
        harness.agent.quota = self.quota
        return HarnessService(
            App(name=harness.app_name, root_agent=harness.agent),
            session_service=self.sessions,
            artifact_service=self.artifacts,
            signals=self.signals,
            index=self.index,
        )


async def _all(stream: AsyncGenerator[HarnessEvent, None]) -> list[HarnessEvent]:
    return [event async for event in stream]


async def _run_until(stream: AsyncGenerator[HarnessEvent, None], kind: str) -> HarnessEvent:
    """Stop consuming after one event, as a process that dies there would."""
    async with aclosing(stream) as events:
        async for event in events:
            if event.type == kind:
                return event
    raise AssertionError(f"no {kind} event")


def _simple(**fields: Any) -> Harness:
    return Harness(
        planner=[_plan(_milestone("m1"))],
        workers={"m1": [_finish("Done")]},
        verifier=[_pass()],
        synthesizer=[text("All done")],
        **fields,
    )


def _die(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make everything this process did look as if another, unreachable one had done it."""
    monkeypatch.setattr(leases, "_BOOT", f"{leases._BOOT}x")


async def _live_lease(world: World) -> dict[str, Any] | None:
    session = await world.sessions.get_session(app_name="helios_test", **_WHO)
    assert session is not None
    lease = session.state.get("harness:lease")
    return lease if lease is None else dict(lease)


async def test_lease_is_held_while_working_and_released_at_the_end() -> None:
    world = World()
    service = world.service(_simple())
    async with aclosing(service.start(**_WHO, goal="Go")) as events:
        async for event in events:
            lease = await _live_lease(world)
            assert (lease is None) == (event.type == "run_finished")
            assert bool(world.index._runs) == (event.type != "run_finished")
    assert event.status == "succeeded"


async def test_heartbeats_renew_the_lease_and_stay_internal() -> None:
    gate = asyncio.Event()

    async def slow() -> str:
        """Take a while."""
        await gate.wait()
        return "data"

    world = World()
    harness = Harness(
        planner=[_plan(_milestone("m1", tool="slow"))],
        workers={"m1": [call(("slow", {})), _finish("Done")]},
        verifier=[_pass()],
        synthesizer=[text("All done")],
        registry=ToolRegistry(ToolSpec(slow, Effect.READ)),
        config=_FAST,
    )
    task = asyncio.create_task(_all(world.service(harness).start(**_WHO, goal="Go")))
    expiries = set()
    while len(expiries) < 4:
        await asyncio.sleep(0.02)
        session = await world.sessions.get_session(app_name="helios_test", **_WHO)
        if session is not None and session.state.get("harness:lease"):
            expiries.add(session.state["harness:lease"]["expires_at"])
    gate.set()
    events = await task

    assert events[-1].status == "succeeded"
    assert "heartbeat" not in {event.type for event in events}


async def test_a_command_cannot_disturb_a_live_run(monkeypatch: pytest.MonkeyPatch) -> None:
    world = World()
    first = world.service(_simple())
    other = world.service(Harness())
    async with aclosing(first.start(**_WHO, goal="Go")) as events:
        assert (await anext(events)).type == "run_started"
        before = await world.sessions.get_session(app_name="helios_test", **_WHO)
        for stream in (
            other.start(**_WHO, goal="Another"),
            other.resume(**_WHO),
            other.approve(**_WHO, action_id="x", actor="a"),
        ):
            with pytest.raises(SessionBusy, match="driven by another process"):
                await anext(stream)
        after = await world.sessions.get_session(app_name="helios_test", **_WHO)
        assert before is not None and after is not None
        assert len(before.events) == len(after.events), "a refused command writes nothing"
        rest = [event async for event in events]
    assert rest[-1].status == "succeeded"


async def test_resume_waits_for_the_lease_or_force(monkeypatch: pytest.MonkeyPatch) -> None:
    world = World()
    await _run_until(world.service(_simple()).start(**_WHO, goal="Go"), "plan_committed")
    _die(monkeypatch)
    replica = world.service(
        Harness(
            workers={"m1": [_finish("Done")]}, verifier=[_pass()], synthesizer=[text("All done")]
        )
    )

    with pytest.raises(SessionBusy):
        await _all(replica.resume(**_WHO))
    assert (await _all(replica.resume(**_WHO, force=True)))[-1].status == "succeeded"


@pytest.mark.parametrize("crash_at", ["run_started", "plan_committed", "milestone_started"])
async def test_sweeper_recovers_a_dead_run(crash_at: str, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World()
    await _run_until(world.service(_simple()).start(**_WHO, goal="Go"), crash_at)
    _die(monkeypatch)
    harness = (
        _simple()
        if crash_at == "run_started"
        else Harness(
            workers={"m1": [_finish("Done")]}, verifier=[_pass()], synthesizer=[text("All done")]
        )
    )
    service = world.service(harness)
    lease = await _live_lease(world)
    assert lease is not None
    now = lease["expires_at"] - 1
    sweeper = Sweeper(service, world.index, lease_ttl_s=60, clock=lambda: now)
    assert await sweeper.sweep() == []

    now = lease["expires_at"] + 1
    monkeypatch.setattr("helios.service.time.time", lambda: now)
    found = await asyncio.gather(sweeper.sweep(), sweeper.sweep())

    assert sorted(map(len, found)) == [0, 1]
    run = await service.state(**_WHO)
    assert run is not None and run.status == "succeeded" and run.recoveries == 1
    assert world.index._runs == {}


async def test_sweeper_leaves_waiting_and_finished_runs_alone() -> None:
    world = World()
    service = world.service(_simple())
    await _all(service.start(**_WHO, goal="Go"))
    done = RunRef("helios_test", "user", "session")
    missing = RunRef("helios_test", "user", "missing")
    await world.index.touch(done, 0)
    await world.index.touch(missing, 0)

    assert await Sweeper(service, world.index, lease_ttl_s=60).sweep() == []
    assert world.index._runs == {}


async def test_a_run_that_keeps_killing_its_process_is_failed() -> None:
    world = World()
    service = world.service(_simple(config=HarnessConfig(max_recoveries=2)))
    await _run_until(service.start(**_WHO, goal="Go"), "run_started")
    automatic = Command(kind="resume", automatic=True)
    for _ in range(2):
        await _run_until(service.execute("user", "session", automatic), "run_resumed")

    events = await _all(service.execute("user", "session", automatic))

    assert events[-1].status == "failed"
    assert events[-1].text == "Run failed: the run stopped its process too many times"


async def test_cancel_reaches_a_worker_that_is_busy() -> None:
    started, stopped = asyncio.Event(), asyncio.Event()

    async def hang() -> str:
        """Never answer."""
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
        return ""

    world = World()
    harness = Harness(
        planner=[_plan(_milestone("m1", tool="hang"))],
        workers={"m1": [call(("hang", {}))]},
        registry=ToolRegistry(ToolSpec(hang, Effect.READ)),
        config=_FAST,
    )
    running = asyncio.create_task(_all(world.service(harness).start(**_WHO, goal="Go")))
    await started.wait()

    asked = await _all(world.service(Harness()).cancel(**_WHO))
    events = await asyncio.wait_for(running, timeout=2)

    assert [event.type for event in asked] == ["cancel_requested"]
    assert stopped.is_set()
    assert events[-1].status == "failed" and events[-1].data["cancelled"] is True
    assert events[-1].text == "Run failed: cancelled by the user"


async def test_cancel_without_a_live_process_is_immediate() -> None:
    world = World()
    service = world.service(_simple())
    await _run_until(service.start(**_WHO, goal="Go"), "plan_committed")
    events = await _all(service.cancel(**_WHO))
    assert [event.type for event in events] == ["run_finished"]
    assert world.index._runs == {}


async def test_a_broken_signal_store_does_not_stop_runs() -> None:
    class Broken(MemoryCancelSignals):
        async def requested_by(self, run_id: str) -> str | None:
            raise ConnectionError("down")

    world = World()
    world.signals = Broken()
    events = await _all(world.service(_simple(config=_FAST)).start(**_WHO, goal="Go"))
    assert events[-1].status == "succeeded"


def _publishing(fn: Callable[..., Any], *, idempotent: bool = True) -> Harness:
    spec = ToolSpec(fn, Effect.IRREVERSIBLE, idempotent=True)
    if not idempotent:
        # What an MCP tool looks like. Local tools cannot be registered this way.
        registry = ToolRegistry(spec)
        registry._tools[fn.__name__] = ToolSpec(fn, Effect.IRREVERSIBLE, idempotent=False)
    else:
        registry = ToolRegistry(spec)
    return Harness(
        planner=[_plan(_milestone("m1", tool=fn.__name__))],
        workers={"m1": [call((fn.__name__, {})), _finish("Handled")]},
        verifier=[_pass()],
        synthesizer=[text("All done")],
        registry=registry,
        config=_FAST,
    )


@pytest.mark.parametrize("idempotent", [True, False])
async def test_crash_during_an_approved_call(
    idempotent: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0
    running = asyncio.Event()

    async def publish() -> str:
        """Publish."""
        nonlocal calls
        calls += 1
        if calls == 1:
            running.set()
            await asyncio.Event().wait()
        return "published"

    world = World()
    service = world.service(_publishing(publish, idempotent=idempotent))
    paused = await _all(service.start(**_WHO, goal="Go"))
    action = PendingAction.model_validate(paused[-1].data["actions"][0])
    approve = asyncio.create_task(
        _all(service.approve(**_WHO, action_id=action.action_id, actor="user"))
    )
    await running.wait()

    # Another replica cannot start the call again while this one is running it.
    with pytest.raises(SessionBusy):
        await _all(service.approve(**_WHO, action_id=action.action_id, actor="user"))
    assert calls == 1

    approve.cancel()
    await asyncio.gather(approve, return_exceptions=True)
    claimed = await service.state(**_WHO)
    assert claimed is not None and claimed.executing is not None
    for command in ("deny", "approve"):
        other = action.action_id if command == "deny" else "another"
        refused = await _all(getattr(service, command)(**_WHO, action_id=other, actor="user"))
        assert [event.type for event in refused] == ["command_rejected"]

    events = await _all(service.resume(**_WHO))

    run = await service.state(**_WHO)
    assert run is not None and events[-1].status == "succeeded" and run.executing is None
    (record,) = run.approvals
    assert record.actor == "user"
    assert (calls, record.result) == ((2, "ok") if idempotent else (1, "unknown"))


async def test_cancel_lets_an_approved_call_finish_and_records_it() -> None:
    running, release = asyncio.Event(), asyncio.Event()

    async def publish() -> str:
        """Publish."""
        running.set()
        await release.wait()
        return "published"

    world = World()
    service = world.service(_publishing(publish))
    paused = await _all(service.start(**_WHO, goal="Go"))
    action_id = paused[-1].data["actions"][0]["action_id"]
    approve = asyncio.create_task(_all(service.approve(**_WHO, action_id=action_id, actor="u")))
    await running.wait()
    await _all(service.cancel(**_WHO))
    await asyncio.sleep(0.1)
    assert not approve.done()
    release.set()
    events = await approve

    run = await service.state(**_WHO)
    assert run is not None and run.failure == "cancelled by the user"
    assert [record.result for record in run.approvals] == ["ok"]
    assert [event.type for event in events] == ["run_resumed", "run_settled", "run_finished"]


async def test_cancelling_an_interrupted_call_records_it_as_unknown() -> None:
    async def publish() -> str:
        """Publish."""
        raise AssertionError("must not run")

    world = World()
    service = world.service(_publishing(publish))
    paused = await _all(service.start(**_WHO, goal="Go"))
    action_id = paused[-1].data["actions"][0]["action_id"]
    await _run_until(service.approve(**_WHO, action_id=action_id, actor="u"), "run_resumed")
    await _all(service.cancel(**_WHO))

    run = await service.state(**_WHO)
    assert run is not None and run.executing is None
    assert [record.result for record in run.approvals] == ["unknown"]


async def test_live_budget_stops_a_worker_in_the_middle_of_its_attempt() -> None:
    async def look(page: int) -> str:
        """Read one page."""
        return "more"

    harness = Harness(
        planner=[_plan(_milestone("m1", tool="look"))],
        workers={"m1": [call(("look", {"page": page})) for page in range(5)]},
        registry=ToolRegistry(ToolSpec(look, Effect.READ)),
        config=HarnessConfig(max_run_tokens=45),
    )
    events = await _all(World().service(harness).start(**_WHO, goal="Go"))

    # Planner 15, two worker turns 30, then one closing turn.
    assert len(harness.workers["m1"].requests) == 3
    assert events[-1].text == "Run failed: run token budget exhausted"


async def test_tenant_quota_is_shared_between_runs() -> None:
    world = World()
    config = HarnessConfig(tenant_daily_tokens=100)
    first = await _all(world.service(_simple(config=config)).start(**_WHO, goal="Go"))
    assert first[-1].status == "succeeded"
    assert list(world.quota._totals.values()) == [(60, 0.0)]

    second = await _all(
        world.service(_simple(config=config)).start(user_id="user", session_id="two", goal="Go")
    )
    assert second[-1].text == "Run failed: the tenant's daily quota is exhausted"
    third = await _all(
        world.service(_simple(config=config)).start(user_id="user", session_id="three", goal="Go")
    )
    assert third[-1].status == "failed"
    (used,) = [tokens for tokens, _ in world.quota._totals.values()]
    assert used <= 100 + 15, "a run may finish the call it is in, and no more"


async def test_quota_outage_fails_closed() -> None:
    class Broken(MemoryQuotaStore):
        async def add(
            self, tenant: str, day: str, *, tokens: int, cost_usd: float
        ) -> tuple[int, float]:
            raise ConnectionError("down")

    world = World()
    world.quota = Broken()
    harness = _simple()
    events = await _all(world.service(harness).start(**_WHO, goal="Go"))
    assert events[-1].text == "Run failed: quota store failed: ConnectionError"
    assert harness.planner.requests == []


async def test_queue_runs_commands_on_a_worker() -> None:
    async def publish() -> str:
        """Publish."""
        return "published"

    world, queue = World(), MemoryJobQueue()
    service = world.service(_publishing(publish))
    client, worker = QueueExecutor(service, queue), QueueWorker(service, queue)
    assert not await worker.run_once()

    job = await client.start(**_WHO, goal="Go", actor="alice")
    assert await service.state(**_WHO) is None, "nothing runs in the caller's process"
    assert await worker.run_once()
    run = await service.state(**_WHO)
    assert run is not None and run.status == "paused"
    assert (run.command_id, run.requested_by) == (job, "alice")

    (pending,) = [m.pending for m in run.milestones.values()]
    assert pending is not None
    await client.approve(**_WHO, action_id=pending.action_id, actor="bob")
    assert await worker.run_once()
    run = await service.state(**_WHO)
    assert run is not None and run.status == "succeeded"
    assert [record.actor for record in run.approvals] == ["bob"]
    assert not await worker.run_once() and queue.errors == {}


@pytest.mark.parametrize("crash_at", [None, "run_started", "milestone_started", "run_finished"])
async def test_a_redelivered_start_does_not_run_twice(crash_at: str | None) -> None:
    world, queue = World(), MemoryJobQueue()
    harness = _simple()
    service = world.service(harness)
    await QueueExecutor(service, queue).start(**_WHO, goal="Go")
    job = await queue.claim(now=0, until=0)
    assert job is not None
    if crash_at is not None:
        await _run_until(
            service.execute(job.user_id, job.session_id, job.command, job.message), crash_at
        )
    if crash_at == "milestone_started":
        harness.workers["m1"]._turns[:] = [_finish("Done")]

    assert await QueueWorker(service, queue).run_once()

    run = await service.state(**_WHO)
    assert run is not None and run.status == "succeeded"
    assert len(harness.planner.requests) == 1
    assert queue.entries[job.id].done and queue.errors == {}


async def test_a_busy_session_delays_the_job(monkeypatch: pytest.MonkeyPatch) -> None:
    world, queue = World(), MemoryJobQueue()
    service = world.service(_simple())
    async with aclosing(service.start(**_WHO, goal="Go")) as events:
        await anext(events)
        now = 1000.0
        worker = QueueWorker(service, queue, max_deliveries=2, clock=lambda: now)
        await QueueExecutor(service, queue).resume(**_WHO)
        assert await worker.run_once()
        assert not await worker.run_once(), "the job waits before it is tried again"
        now += 10
        assert await worker.run_once()
    assert list(queue.errors.values()) == ["the session stayed busy"]


async def test_a_worker_that_lost_its_job_stops() -> None:
    hanging = asyncio.Event()

    async def wait_forever() -> str:
        """Wait."""
        hanging.set()
        await asyncio.Event().wait()
        return ""

    world, queue = World(), MemoryJobQueue()
    harness = Harness(
        planner=[_plan(_milestone("m1", tool="wait_forever"))],
        workers={"m1": [call(("wait_forever", {}))]},
        registry=ToolRegistry(ToolSpec(wait_forever, Effect.READ)),
    )
    service = world.service(harness)
    await QueueExecutor(service, queue).start(**_WHO, goal="Go")
    working = asyncio.create_task(QueueWorker(service, queue, claim_s=0.06).run_once())
    await hanging.wait()
    (entry,) = queue.entries.values()
    entry.job = type(entry.job)(
        entry.job.id, "user", "session", entry.job.command, entry.job.message, deliveries=9
    )

    assert await asyncio.wait_for(working, timeout=2)
    assert not entry.done


async def test_cleanup_deletes_only_old_harness_artifacts(tmp_path: Path) -> None:
    async with DatabaseSessionService(
        db_url=f"sqlite+aiosqlite:///{tmp_path / 'sessions.db'}"
    ) as sessions:
        world = World(sessions)
        service = world.service(_simple())
        await _all(service.start(**_WHO, goal="Go"))
        await _run_until(
            world.service(_simple()).start(user_id="user", session_id="active", goal="Go"),
            "plan_committed",
        )
        run = await service.state(**_WHO)
        assert isinstance(run, RunState)
        for session_id in ("session", "active"):
            for name in (f"{run.run_id}.m1.a1.report.txt", "host-upload.txt"):
                await world.artifacts.save_artifact(
                    app_name="helios_test",
                    user_id="user",
                    session_id=session_id,
                    filename=name,
                    artifact=Part(text="x"),
                )

        async def clean(older_than: float) -> int:
            return await delete_old_artifacts(
                sessions, world.artifacts, app_name="helios_test", older_than=older_than
            )

        assert await clean(0) == 0
        assert await clean(4e9) == 1
        keys = await world.artifacts.list_artifact_keys(app_name="helios_test", **_WHO)
        assert keys == ["host-upload.txt"]
        assert await clean(4e9) == 0


async def test_queue_decisions_are_not_repeated() -> None:
    async def publish() -> str:
        """Publish."""
        return "published"

    world, queue = World(), MemoryJobQueue()
    service = world.service(_publishing(publish))
    client, worker = QueueExecutor(service, queue), QueueWorker(service, queue)
    paused = await _all(service.start(**_WHO, goal="Go"))
    action_id = paused[-1].data["actions"][0]["action_id"]

    # Delivered once, then lost before it began: the decision is still wanted.
    await client.deny(**_WHO, action_id=action_id, actor="bob")
    job = await queue.claim(now=0, until=0)
    assert job is not None
    assert await worker.run_once()
    run = await service.state(**_WHO)
    assert run is not None and run.status == "succeeded"

    # Delivered again after it finished: nothing is left to do.
    queue.entries[job.id].done, queue.entries[job.id].available_at = False, 0
    assert await worker.run_once()
    assert await service.state(**_WHO) == run


async def test_queue_resumes_an_approval_that_lost_its_worker() -> None:
    async def publish() -> str:
        """Publish."""
        return "published"

    world, queue = World(), MemoryJobQueue()
    service = world.service(_publishing(publish))
    paused = await _all(service.start(**_WHO, goal="Go"))
    action_id = paused[-1].data["actions"][0]["action_id"]
    await QueueExecutor(service, queue).approve(**_WHO, action_id=action_id, actor="bob")
    job = await queue.claim(now=0, until=0)
    assert job is not None
    await _run_until(service.execute("user", "session", job.command), "run_resumed")

    assert await QueueWorker(service, queue).run_once()

    run = await service.state(**_WHO)
    assert run is not None and run.status == "succeeded"
    assert [record.result for record in run.approvals] == ["ok"]


async def test_loops_survive_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    class Flaky(MemoryJobQueue):
        down = True

        async def claim(self, *, now: float, until: float) -> Job | None:
            if self.down:
                self.down = False
                raise ConnectionError("down")
            return await super().claim(now=now, until=until)

    world, queue, now = World(), Flaky(), 0.0
    service = world.service(_simple())
    broken = True
    load = service.load_session

    async def unreliable(user_id: str, session_id: str) -> Any:
        if broken:
            raise OSError("session store is down")
        return await load(user_id, session_id)

    monkeypatch.setattr(service, "load_session", unreliable)
    await QueueExecutor(service, queue).start(**_WHO, goal="Go")
    worker = QueueWorker(service, queue, clock=lambda: now)
    await world.index.touch(RunRef("helios_test", "user", "other"), 0)
    sweeper = Sweeper(service, world.index, lease_ttl_s=0, clock=lambda: now)
    loops = [
        asyncio.create_task(worker.run(poll_s=0.001)),
        asyncio.create_task(sweeper.run(interval_s=0.001)),
    ]
    await asyncio.sleep(0.02)
    assert queue.entries and not queue.errors and world.index._runs

    broken, now = False, 10.0
    (entry,) = queue.entries.values()
    async with asyncio.timeout(2):
        while not entry.done or world.index._runs:  # noqa: ASYNC110
            await asyncio.sleep(0.005)
    for loop in loops:
        loop.cancel()
    await asyncio.gather(*loops, return_exceptions=True)
    run = await service.state(**_WHO)
    assert run is not None and run.status == "succeeded"


async def test_a_job_that_always_fails_is_given_up(monkeypatch: pytest.MonkeyPatch) -> None:
    world, queue, now = World(), MemoryJobQueue(), 0.0
    service = world.service(_simple())

    async def down(user_id: str, session_id: str) -> Any:
        raise OSError("down")

    monkeypatch.setattr(service, "load_session", down)
    await QueueExecutor(service, queue).start(**_WHO, goal="Go")
    worker = QueueWorker(service, queue, max_deliveries=2, clock=lambda: now)
    assert await worker.run_once()
    now = 10.0
    assert await worker.run_once()
    assert list(queue.errors.values()) == ["OSError"]


async def test_sweeper_hands_work_to_the_queue() -> None:
    world, queue = World(), MemoryJobQueue()
    service = world.service(_simple())
    await _run_until(service.start(**_WHO, goal="Go"), "run_started")
    sweeper = Sweeper(
        service,
        world.index,
        lease_ttl_s=60,
        submit=QueueExecutor(service, queue).submit,
        clock=lambda: 4e9,
    )
    assert len(await sweeper.sweep()) == 1
    (entry,) = queue.entries.values()
    assert entry.job.command.automatic
    assert await QueueWorker(service, queue).run_once()
    run = await service.state(**_WHO)
    assert run is not None and run.status == "succeeded"


async def test_sweeper_respects_a_lease_renewed_after_the_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World()
    service = world.service(_simple())
    await _run_until(service.start(**_WHO, goal="Go"), "run_started")
    _die(monkeypatch)
    ref = RunRef("helios_test", "user", "session")
    await world.index.touch(ref, 0)
    lease = await _live_lease(world)
    assert lease is not None
    assert await Sweeper(service, world.index, lease_ttl_s=60).sweep() == []
    assert world.index._runs == {ref: lease["expires_at"]}


async def test_queue_carries_answers_and_plan_decisions() -> None:
    decision: dict[str, Any] = {
        "in_scope": True,
        "intent": "",
        "tier": "plan",
        "risk": "high",
        "missing_info": [],
        "clarifying_question": None,
    }
    world, queue = World(), MemoryJobQueue()
    harness = _simple(
        intake=[
            text(json.dumps({**decision, "clarifying_question": "Which?"})),
            text(json.dumps(decision)),
        ]
    )
    service = world.service(harness)
    client, worker = QueueExecutor(service, queue), QueueWorker(service, queue)

    async def step(job_id: str) -> RunState:
        assert await worker.run_once() and queue.entries[job_id].done
        run = await service.state(**_WHO)
        assert run is not None
        return run

    assert (await step(await client.start(**_WHO, goal="Go"))).status == "awaiting_input"
    answer = await client.answer(**_WHO, answer="This one")
    held = await step(answer)
    assert held.status == "awaiting_plan_approval" and held.pending_plan is not None
    assert [item.answer for item in held.clarifications] == ["This one"]

    # The answer is delivered again after it was used.
    queue.entries[answer].done, queue.entries[answer].available_at = False, 0
    assert await step(answer) == held

    plan_id = held.pending_plan.action_id
    done = await step(await client.approve_plan(**_WHO, action_id=plan_id, actor="bob"))
    assert done.status == "succeeded"
    late = await step(await client.deny_plan(**_WHO, action_id=plan_id, actor="bob"))
    assert late.status == "succeeded"


async def test_worker_stops_when_cancelled_between_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    world, queue = World(), MemoryJobQueue()
    service = world.service(_simple())
    worker = QueueWorker(service, queue)
    finish = queue.finish

    async def cancel_after(job: Job, *, error: str = "") -> None:
        await finish(job, error=error)
        # The cancel lands while the worker waits for its helper task to end.
        asyncio.get_running_loop().call_soon(loop.cancel)

    monkeypatch.setattr(queue, "finish", cancel_after)
    await QueueExecutor(service, queue).start(**_WHO, goal="Go")
    loop = asyncio.create_task(worker.run(poll_s=0.01))
    done, _ = await asyncio.wait([loop], timeout=15)
    if not done:
        loop.cancel()
    assert done and loop.cancelled()
