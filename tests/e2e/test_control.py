import json
import os
from collections.abc import Sequence
from contextlib import aclosing
from pathlib import Path
from typing import Any

import pytest
from google.adk.apps import App
from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService
from google.genai import types

from helios import orchestrator
from helios.config import HarnessConfig
from helios.contracts import ApprovalRecord, Command, PendingAction, RunState
from helios.tools.execution import args_sha256, idempotency_key
from helios.tools.registry import Effect, ToolRegistry, ToolSpec
from tests.e2e.test_failure import _prompt, _starts
from tests.e2e.test_success import _answer, _finish, _milestone, _pass, _plan, _state
from tests.support.harness import Harness, helios_metadata
from tests.support.scripted_llm import Turn, call, text


@pytest.fixture(autouse=True)
def clear_helios_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ:
        if name.upper().startswith("HELIOS_"):
            monkeypatch.delenv(name)


@pytest.fixture
def publisher() -> tuple[ToolRegistry, list[tuple[str, dict[str, Any]]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    receipts: dict[str, dict[str, str]] = {}

    async def publish(title: str, options: dict[str, list[str]]) -> dict[str, str]:
        """Publish the report and return its receipt."""
        key = idempotency_key()
        calls.append((key, {"title": title, "options": options}))
        return receipts.setdefault(key, {"receipt": f"Published {title}"})

    return ToolRegistry(ToolSpec(publish, Effect.IRREVERSIBLE, idempotent=True)), calls


def _arguments(title: str) -> dict[str, Any]:
    return {"title": title, "options": {"audiences": ["reviewers", "editors"]}}


def _request_publish(title: str) -> Turn:
    return call(("publish", _arguments(title)))


def _publishing_run(registry: ToolRegistry, *, later_plans: Sequence[Turn] = ()) -> Harness:
    return Harness(
        planner=[_plan(_milestone("m1", tool="publish")), *later_plans],
        workers={"m1": [_request_publish("Draft"), _finish("Handled publication")]},
        verifier=[_pass()],
        synthesizer=[text("Publication handled")],
        registry=registry,
    )


def _actions(events: list[Event]) -> list[PendingAction]:
    event = events[-1]
    assert helios_metadata(event)["type"] == "approval_required"
    actions = [PendingAction.model_validate(item) for item in helios_metadata(event)["actions"]]
    assert all(action.action_id in _answer(event) for action in actions)
    return actions


async def _submit(harness: Harness, command: Command, message: str) -> list[Event]:
    await harness.session()
    async with Runner(
        app=App(name=harness.app_name, root_agent=harness.agent),
        session_service=harness.session_service,
        artifact_service=harness.artifact_service,
    ) as runner:
        async with aclosing(
            runner.run_async(
                user_id=harness.user_id,
                session_id=harness.session_id,
                new_message=types.Content(role="user", parts=[types.Part(text=message)]),
                state_delta={"harness:command": command.model_dump(mode="json")},
            )
        ) as stream:
            return [event async for event in stream]


@pytest.mark.parametrize(
    ("raw", "message", "expected"),
    [
        (
            {"kind": "start", "actor": "reviewer"},
            "/approve action-1",
            Command(kind="start", actor="reviewer"),
        ),
        (
            {"kind": "deny", "action_id": "a1", "actor": "reviewer"},
            "/cancel",
            Command(kind="deny", action_id="a1", actor="reviewer"),
        ),
        (None, "/resume", Command(kind="resume")),
        (None, "/cancel", Command(kind="cancel")),
        (None, "/approve action-1", Command(kind="approve", action_id="action-1")),
        (None, "/deny action-1", Command(kind="deny", action_id="action-1")),
        (None, "/approve", Command(kind="start")),
        (None, "/approve  action-1", Command(kind="start")),
        (None, "/approve\taction-1", Command(kind="start")),
        (None, "/deny action-1 as editor", Command(kind="start")),
        (None, " /resume", Command(kind="start")),
        (None, "/resume\n", Command(kind="start")),
        (None, "/cancel and start over", Command(kind="start")),
        (None, "/resumed", Command(kind="start")),
    ],
)
def test_parse_command(raw: dict[str, str] | None, message: str, expected: Command) -> None:
    assert orchestrator.parse_command(raw, message) == expected


async def test_irreversible_action_pauses_with_exact_arguments(
    publisher: tuple[ToolRegistry, list[tuple[str, dict[str, Any]]]],
) -> None:
    registry, calls = publisher
    harness = _publishing_run(registry)

    events = await harness.run("Publish the draft")

    (pending,) = _actions(events)
    assert pending.args == _arguments("Draft")
    assert pending.tool == "publish" and pending.milestone_id == "m1"
    assert _state(events[-1]).status == "paused"
    assert calls == []
    assert len(harness.workers["m1"].requests) == 1

    resumed = await harness.run("/resume")
    assert _actions(resumed) == [pending]
    assert resumed[0].actions.state_delta["harness:command"] is None
    assert len(harness.workers["m1"].requests) == 1 and calls == []


async def test_approve_runs_the_stored_call_once_and_continues(
    publisher: tuple[ToolRegistry, list[tuple[str, dict[str, Any]]]],
) -> None:
    registry, calls = publisher
    harness = _publishing_run(registry)
    (pending,) = _actions(await harness.run("Publish the draft"))

    events = await _submit(
        harness,
        Command(kind="approve", action_id=pending.action_id, actor="authenticated-reviewer"),
        f"/deny {pending.action_id}",
    )

    final = _state(events[-1])
    assert final.status == "succeeded"
    assert calls == [(pending.action_id, pending.args)]
    assert final.approvals == [
        ApprovalRecord(
            action_id=pending.action_id,
            tool="publish",
            args_sha256=args_sha256(pending.args),
            decision="approved",
            actor="authenticated-reviewer",
            decided_at=final.approvals[0].decided_at,
            result="ok",
        )
    ]
    assert final.approvals[0].decided_at > 0
    notes = json.loads(_prompt(harness.workers["m1"], 1))["approved_action_results"]
    assert "Published Draft" in notes[0]
    assert events[0].actions.state_delta["harness:command"] is None


async def test_verifier_is_told_what_the_harness_ran(
    publisher: tuple[ToolRegistry, list[tuple[str, dict[str, Any]]]],
) -> None:
    harness = _publishing_run(publisher[0])
    (pending,) = _actions(await harness.run("Publish the draft"))
    await harness.run(f"/approve {pending.action_id}")

    prompt = harness.verifier.seen_text()
    assert "<approved_actions>" in prompt and "publish" in prompt.split("<approved_actions>")[1]


async def test_deny_never_runs_the_action(
    publisher: tuple[ToolRegistry, list[tuple[str, dict[str, Any]]]],
) -> None:
    registry, calls = publisher
    harness = _publishing_run(registry)
    (pending,) = _actions(await harness.run("Publish the draft"))

    events = await harness.run(f"/deny {pending.action_id}")

    assert _state(events[-1]).status == "succeeded"
    assert calls == []
    (record,) = _state(events[-1]).approvals
    assert record.action_id == pending.action_id and record.decision == "denied"
    notes = json.loads(_prompt(harness.workers["m1"], 1))["approved_action_results"]
    assert "denied" in notes[0].lower() and "do not try again" in notes[0].lower()


async def test_two_pending_actions_are_decided_separately(
    publisher: tuple[ToolRegistry, list[tuple[str, dict[str, Any]]]],
) -> None:
    registry, calls = publisher
    harness = Harness(
        planner=[_plan(_milestone("m1", tool="publish"), _milestone("m2", tool="publish"))],
        workers={mid: [_request_publish(mid), _finish(f"Handled {mid}")] for mid in ("m1", "m2")},
        verifier=[_pass(), _pass()],
        synthesizer=[text("Both handled")],
        registry=registry,
        config=HarnessConfig(max_parallel=2),
    )
    first, second = _actions(await harness.run("Publish both drafts"))

    one_decision = await harness.run(f"/approve {first.action_id}")

    assert _state(one_decision[-1]).status == "paused"
    assert _actions(one_decision) == [second]
    assert calls == [(first.action_id, first.args)]
    assert all(len(worker.requests) == 1 for worker in harness.workers.values())

    both = await harness.run(f"/deny {second.action_id}")

    assert _state(both[-1]).status == "succeeded"
    assert [approval.decision for approval in _state(both[-1]).approvals] == ["approved", "denied"]
    assert calls == [(first.action_id, first.args)]


@pytest.mark.parametrize(
    ("state", "command"),
    [
        ("empty", "/resume"),
        ("empty", "/cancel"),
        ("empty", "/approve unknown"),
        ("empty", "/deny unknown"),
        ("terminal", "/resume"),
        ("terminal", "/cancel"),
        ("terminal", "/approve unknown"),
        ("terminal", "/deny unknown"),
        ("active", "A different goal"),
        ("active", "/approve unknown"),
        ("paused", "/approve unknown"),
        ("paused", "/deny unknown"),
    ],
)
async def test_commands_are_rejected_in_the_wrong_state(
    state: str, command: str, publisher: tuple[ToolRegistry, list[tuple[str, dict[str, Any]]]]
) -> None:
    registry, calls = publisher
    before = None
    if state == "empty":
        harness = Harness()
    elif state == "terminal":
        harness = Harness(planner=[_plan(direct_answer="Already done")])
        before = _state((await harness.run("First goal"))[-1])
    elif state == "active":
        harness = Harness(planner=[_plan(_milestone("m1"))])
        before = _state((await harness.run("First goal", stop_after="plan_committed"))[-1])
    else:
        harness = _publishing_run(registry)
        before = _state((await harness.run("Publish the draft"))[-1])
    routes = list(harness.routes)

    events = await harness.run(command)

    assert [helios_metadata(event)["type"] for event in events] == ["command_rejected"]
    assert _answer(events[0])
    assert events[0].actions.state_delta["harness:command"] is None
    raw_state = (await harness.session()).state.get("harness:run")
    assert (RunState.model_validate(raw_state) if raw_state is not None else None) == before
    assert harness.routes == routes and calls == []


async def test_command_does_not_leak_into_the_next_message(
    publisher: tuple[ToolRegistry, list[tuple[str, dict[str, Any]]]],
) -> None:
    registry, calls = publisher
    harness = _publishing_run(registry, later_plans=[_plan(direct_answer="New answer")])
    paused = await harness.run("Publish the draft")
    (pending,) = _actions(paused)
    await _submit(harness, Command(kind="approve", action_id=pending.action_id), "Approve it")

    new = await harness.run("A plain new goal")

    assert _state(new[-1]).goal == "A plain new goal"
    assert _state(new[-1]).run_id != _state(paused[-1]).run_id
    assert _answer(new[-1]) == "New answer"
    assert (await harness.session()).state["harness:command"] is None
    assert calls == [(pending.action_id, pending.args)]


@pytest.mark.parametrize(
    ("crash_at", "expected_starts"),
    [
        ("plan_committed", [("m1", 1), ("m2", 1)]),
        ("milestone_started", [("m1", 2), ("m2", 1)]),
        ("milestone_result", [("m2", 1)]),
        ("run_settled", []),
    ],
)
async def test_crash_and_resume_at_every_commit(
    tmp_path: Path, crash_at: str, expected_starts: list[tuple[str, int]]
) -> None:
    url = f"sqlite+aiosqlite:///{tmp_path / 'sessions.db'}"
    async with DatabaseSessionService(db_url=url) as first_service:
        original = Harness(
            planner=[_plan(_milestone("m1"), _milestone("m2", "m1"))],
            workers={"m1": [_finish("Verified source")], "m2": [_finish("Verified report")]},
            verifier=[_pass(), _pass()],
            session_service=first_service,
        )
        stopped = await original.run("Verify the sources", stop_after=crash_at)
        before = _state(stopped[-1])
        assert helios_metadata(stopped[-1])["type"] == crash_at

    async with DatabaseSessionService(db_url=url) as fresh_service:
        resumed = Harness(
            workers={mid: [_finish(f"Verified {mid}")] for mid, _ in expected_starts},
            verifier=[_pass() for _ in expected_starts],
            synthesizer=[text("Resumed answer")],
            session_service=fresh_service,
        )

        result = await resumed.run("/resume")

        assert helios_metadata(result[0])["type"] == "run_resumed"
        assert _starts(result) == expected_starts
        assert resumed.planner.requests == []
        after = _state(result[-1])
        assert after.run_id == before.run_id and after.goal == before.goal
        assert after.status == "succeeded"
        assert _answer(result[-1]) == "Resumed answer"
        assert after.active_seconds >= before.active_seconds
        assert set((await resumed.session()).state["harness:global_memory"]) == {"m1", "m2"}


async def test_crash_between_action_and_commit_reuses_the_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    publisher: tuple[ToolRegistry, list[tuple[str, dict[str, Any]]]],
) -> None:
    registry, calls = publisher
    decide = orchestrator.decide
    crashed = False

    def crash_once(run: RunState, record: ApprovalRecord, note: str) -> RunState:
        nonlocal crashed
        if not crashed:
            crashed = True
            raise RuntimeError("simulated crash before committing approval")
        return decide(run, record, note)

    monkeypatch.setattr(orchestrator, "decide", crash_once)
    url = f"sqlite+aiosqlite:///{tmp_path / 'sessions.db'}"
    async with DatabaseSessionService(db_url=url) as first_service:
        original = Harness(
            planner=[_plan(_milestone("m1", tool="publish"))],
            workers={"m1": [_request_publish("Draft")]},
            registry=registry,
            session_service=first_service,
        )
        (pending,) = _actions(await original.run("Publish the draft"))
        command = Command(kind="approve", action_id=pending.action_id, actor="reviewer")
        with pytest.raises(RuntimeError, match="simulated crash"):
            await _submit(original, command, "Approve the draft")
        saved = await original.session()
        before = RunState.model_validate(saved.state["harness:run"])
        assert before.milestones["m1"].pending == pending
        assert before.approvals == []
        assert saved.state["harness:command"] is None

    async with DatabaseSessionService(db_url=url) as fresh_service:
        resumed = Harness(
            workers={"m1": [_finish("Handled publication")]},
            verifier=[_pass()],
            synthesizer=[text("Publication handled")],
            registry=registry,
            session_service=fresh_service,
        )

        events = await resumed.run(f"/approve {pending.action_id}")

    assert _state(events[-1]).status == "succeeded"
    assert calls == [(pending.action_id, pending.args), (pending.action_id, pending.args)]
    assert len(_state(events[-1]).approvals) == 1


async def test_cancel_fails_the_run() -> None:
    harness = Harness(planner=[_plan(_milestone("m1")), _plan(direct_answer="A fresh answer")])
    before = _state((await harness.run("First goal", stop_after="plan_committed"))[-1])

    cancelled = await harness.run("/cancel")

    assert cancelled[0].actions.state_delta["harness:command"] is None
    failed = _state(cancelled[-1])
    assert failed.status == "failed" and failed.run_id == before.run_id
    assert failed.failure == "cancelled by the user"
    assert _answer(cancelled[-1]) == "Run failed: cancelled by the user"
    assert not any(role == "worker" for role, _ in harness.routes)

    new = await harness.run("Another goal")
    assert _answer(new[-1]) == "A fresh answer"
    assert _state(new[-1]).run_id != before.run_id
