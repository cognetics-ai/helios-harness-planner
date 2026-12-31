import os
from collections.abc import AsyncGenerator
from contextlib import aclosing
from pathlib import Path
from typing import Any

import pytest
from google.adk.apps import App
from google.adk.errors import StaleSessionError
from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService

from helios.contracts import RunState
from helios.service import HarnessEvent, HarnessService, SessionBusy
from helios.tools.registry import Effect, ToolRegistry, ToolSpec
from tests.e2e.test_control import _publishing_run
from tests.e2e.test_success import _plan
from tests.support.harness import Harness

_USER = "app-user"
_SESSION = "app-session"


@pytest.fixture(autouse=True)
def clear_helios_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ:
        if name.upper().startswith("HELIOS_"):
            monkeypatch.delenv(name)


def _service(harness: Harness) -> HarnessService:
    return HarnessService(
        App(name=harness.app_name, root_agent=harness.agent),
        session_service=harness.session_service,
        artifact_service=harness.artifact_service,
    )


async def test_start_streams_typed_events(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = Harness(planner=[_plan(direct_answer="Hello")])
    service = _service(harness)
    original_run = Runner.run_async

    def run_with_user_message(runner: Runner, **kwargs: Any) -> AsyncGenerator[Event, None]:
        kwargs["yield_user_message"] = True
        return original_run(runner, **kwargs)

    monkeypatch.setattr(Runner, "run_async", run_with_user_message)

    events = [
        event async for event in service.start(user_id=_USER, session_id=_SESSION, goal="Say hello")
    ]

    assert all(isinstance(event, HarnessEvent) for event in events)
    assert [event.type for event in events] == ["run_started", "plan_committed", "run_finished"]
    assert {event.run_id for event in events} == {events[-1].run_id}
    assert events[-1].run_id
    assert events[0].text is None
    assert events[1].data == {"milestones": []}
    assert events[-1].status == "succeeded"
    assert events[-1].text == "Hello"


async def test_start_creates_the_session_if_missing() -> None:
    harness = Harness(planner=[_plan(direct_answer="New answer")])
    service = _service(harness)

    assert (
        await harness.session_service.get_session(
            app_name=harness.app_name, user_id=_USER, session_id=_SESSION
        )
        is None
    )
    events = [
        event async for event in service.start(user_id=_USER, session_id=_SESSION, goal="New goal")
    ]

    session = await harness.session_service.get_session(
        app_name=harness.app_name, user_id=_USER, session_id=_SESSION
    )
    assert session is not None
    assert session.id == _SESSION
    assert session.state["harness:run"]["run_id"] == events[-1].run_id


async def test_goal_that_looks_like_a_command_is_a_goal() -> None:
    harness = Harness(planner=[_plan(direct_answer="Treated as a goal")])
    service = _service(harness)

    events = [
        event
        async for event in service.start(user_id=_USER, session_id=_SESSION, goal="/approve x")
    ]

    assert events[0].type == "run_started"
    assert events[-1].text == "Treated as a goal"
    state = await service.state(user_id=_USER, session_id=_SESSION)
    assert state is not None and state.goal == "/approve x"
    assert "<goal>\\n/approve x\\n</goal>" in harness.planner.seen_text()


async def test_approve_records_the_caller() -> None:
    called: list[str] = []

    async def publish(title: str, options: dict[str, list[str]]) -> str:
        """Publish the selected draft."""
        called.append(title)
        return "Draft published"

    harness = _publishing_run(ToolRegistry(ToolSpec(publish, Effect.IRREVERSIBLE, idempotent=True)))
    service = _service(harness)
    paused = [
        event
        async for event in service.start(
            user_id=_USER, session_id=_SESSION, goal="Publish the draft"
        )
    ]
    assert paused[-1].type == "approval_required"
    (pending,) = paused[-1].data["actions"]
    assert called == []

    events = [
        event
        async for event in service.approve(
            user_id=_USER,
            session_id=_SESSION,
            action_id=pending["action_id"],
            actor="reviewer@example.test",
        )
    ]

    state = await service.state(user_id=_USER, session_id=_SESSION)
    assert state is not None
    assert events[-1].status == "succeeded" and called == ["Draft"]
    (record,) = state.approvals
    assert record.actor == "reviewer@example.test"
    assert record.action_id == pending["action_id"] and record.decision == "approved"


async def test_stale_writer_becomes_session_busy(tmp_path: Path) -> None:
    url = f"sqlite+aiosqlite:///{tmp_path / 'sessions.db'}"
    async with (
        DatabaseSessionService(db_url=url) as first_db,
        DatabaseSessionService(db_url=url) as second_db,
    ):
        first = _service(
            Harness(planner=[_plan(direct_answer="Old answer")], session_service=first_db)
        )
        second = _service(Harness(session_service=second_db))

        async with aclosing(
            first.start(user_id=_USER, session_id=_SESSION, goal="Original goal")
        ) as events:
            assert (await anext(events)).type == "run_started"
            newer = [event async for event in second.cancel(user_id=_USER, session_id=_SESSION)]
            assert newer[-1].status == "failed"
            with pytest.raises(SessionBusy) as exc_info:
                await anext(events)

        assert isinstance(exc_info.value.__cause__, StaleSessionError)
        state = await second.state(user_id=_USER, session_id=_SESSION)
        assert state is not None and state.failure == "cancelled by the user"


async def test_state_returns_the_run_or_none() -> None:
    harness = Harness(planner=[_plan(direct_answer="The answer")])
    service = _service(harness)
    assert await service.state(user_id=_USER, session_id=_SESSION) is None

    await harness.session_service.create_session(
        app_name=harness.app_name, user_id=_USER, session_id=_SESSION
    )
    assert await service.state(user_id=_USER, session_id=_SESSION) is None

    events = [
        event async for event in service.start(user_id=_USER, session_id=_SESSION, goal="Question")
    ]
    state = await service.state(user_id=_USER, session_id=_SESSION)

    assert isinstance(state, RunState)
    assert state.run_id == events[-1].run_id
    assert state.status == "succeeded"
    assert state.final_answer == "The answer"


async def test_closing_the_service_stream_closes_the_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = Harness()
    service = _service(harness)
    original_run = Runner.run_async
    closed = False

    async def observed_run(runner: Runner, **kwargs: Any) -> AsyncGenerator[Event, None]:
        nonlocal closed
        try:
            async with aclosing(original_run(runner, **kwargs)) as events:
                async for event in events:
                    yield event
        finally:
            closed = True

    monkeypatch.setattr(Runner, "run_async", observed_run)

    async with aclosing(
        service.start(user_id=_USER, session_id=_SESSION, goal="Pause the consumer")
    ) as events:
        assert (await anext(events)).type == "run_started"

    assert closed
    assert harness.planner.requests == []
