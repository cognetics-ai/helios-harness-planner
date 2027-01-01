import asyncio
import json
import os
from collections.abc import Mapping
from typing import Any
from unittest.mock import Mock

import pytest
from google.adk.artifacts import InMemoryArtifactService
from google.adk.runners import Runner
from google.genai import types

from helios.artifacts import ArtifactStore
from helios.config import HarnessConfig
from helios.contracts import (
    MemoryEntry,
    MilestoneSpec,
    MilestoneState,
    MilestoneStatus,
    OutcomeStatus,
    RunState,
    RunStatus,
    WorkerOutcome,
)
from helios.tools.execution import action_id, args_sha256
from helios.tools.registry import Effect, ToolRegistry, ToolSpec
from helios.worker import run_worker
from tests.support.scripted_llm import ScriptedLlm, call, text


@pytest.fixture(autouse=True)
def clear_helios_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ:
        if name.upper().startswith("HELIOS_"):
            monkeypatch.delenv(name)


@pytest.fixture
def store() -> ArtifactStore:
    return ArtifactStore(
        InMemoryArtifactService(),
        app_name="helios",
        user_id="user",
        session_id="parent",
        run_id="r1",
    )


@pytest.fixture
def domain_tools() -> tuple[ToolRegistry, list[str]]:
    called: list[str] = []

    async def lookup(query: str) -> dict[str, str]:
        """Look up a source."""
        called.append("lookup")
        return {"source": query}

    async def hidden_lookup() -> str:
        """Look up an unrelated source."""
        called.append("hidden_lookup")
        return "unrelated source"

    async def save_draft(body: str) -> str:
        """Save the draft."""
        called.append("save_draft")
        return body

    async def publish(body: str) -> str:
        """Publish the finalized draft."""
        called.append("publish")
        return body

    return (
        ToolRegistry(
            ToolSpec(lookup, Effect.READ),
            ToolSpec(hidden_lookup, Effect.READ),
            ToolSpec(save_draft, Effect.WRITE, idempotent=True, untrusted_output=False),
            ToolSpec(publish, Effect.IRREVERSIBLE, idempotent=True),
        ),
        called,
    )


def _milestone(
    mid: str,
    *,
    dependencies: tuple[str, ...] = (),
    allowed: tuple[str, ...] = (),
    expected: tuple[str, ...] = (),
    status: MilestoneStatus = MilestoneStatus.RUNNING,
    attempts: int = 1,
    feedback: str = "",
    carryover: tuple[str, ...] = (),
) -> MilestoneState:
    return MilestoneState(
        spec=MilestoneSpec(
            id=mid,
            title=f"Milestone {mid}",
            objective="Summarize the assigned source",
            depends_on=list(dependencies),
            allowed_tools=list(allowed),
            expected_artifacts=list(expected),
            acceptance_criteria=[],
        ),
        status=status,
        attempts=attempts,
        feedback=feedback,
        carryover=list(carryover),
    )


def _run(*milestones: MilestoneState) -> RunState:
    return RunState(
        run_id="r1",
        goal="private-overall-goal",
        status=RunStatus.EXECUTING,
        milestones={item.spec.id: item for item in milestones},
    )


async def _attempt(
    model: ScriptedLlm,
    store: ArtifactStore,
    registry: ToolRegistry,
    *milestones: MilestoneState,
    config: HarnessConfig | None = None,
    memory: Mapping[str, MemoryEntry] | None = None,
) -> WorkerOutcome:
    return await run_worker(
        _run(*milestones),
        milestones[-1].spec.id,
        memory or {},
        store=store,
        registry=registry,
        router=Mock(return_value=model),
        config=config or HarnessConfig(),
    )


def _brief(model: ScriptedLlm) -> dict[str, Any]:
    message = model.requests[0].contents[0]
    assert message.role == "user"
    assert message.parts is not None and message.parts[0].text is not None
    brief: dict[str, Any] = json.loads(message.parts[0].text)
    return brief


@pytest.mark.parametrize("cleanup_fails", [False, True], ids=["normal", "error-after-finish"])
async def test_finishes_with_summary_artifacts_and_usage(
    store: ArtifactStore,
    domain_tools: tuple[ToolRegistry, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    cleanup_fails: bool,
) -> None:
    registry, called = domain_tools
    if cleanup_fails:
        original_close = Runner.close

        async def failing_close(runner: Runner) -> None:
            await original_close(runner)
            raise RuntimeError("cleanup failed after the accepted finish")

        monkeypatch.setattr(Runner, "close", failing_close)

    model = ScriptedLlm(
        call(("lookup", {"query": "source A"})),
        call(("write_artifact", {"name": "report.md", "content": "The full report"})),
        call(("finish_task", {"summary": "Report verified", "artifacts": ["report.md"]})),
    )
    milestone = _milestone("m1", allowed=("lookup",), expected=("report.md",))
    config = HarnessConfig(max_iterations=2, max_tool_calls=7)

    outcome = await _attempt(model, store, registry, milestone, config=config)

    assert outcome.status == OutcomeStatus.FINISHED
    assert outcome.summary == "Report verified"
    assert outcome.turns == len(model.requests) == 3
    assert outcome.tokens == 45
    assert outcome.tainted
    assert called == ["lookup"]
    assert len(outcome.artifacts) == 1
    assert outcome.artifacts[0].key == "r1.m1.a1.report.md"
    assert await store.get(outcome.artifacts[0]) == "The full report"
    assert [(entry.tool, entry.status, entry.args_sha256) for entry in outcome.ledger] == [
        ("lookup", "ok", args_sha256({"query": "source A"}))
    ]
    instruction = str(model.requests[0].config.system_instruction)
    assert "2 turns and 7 tool calls" in instruction


async def test_brief_contains_ancestors_only(store: ArtifactStore) -> None:
    prior = await store.put("m1.a1", "source.md", "private-artifact-content")
    memory = {
        "m1": MemoryEntry(
            milestone_id="m1",
            title="Sources",
            summary="Grandparent summary",
            artifacts=[prior],
            tainted=False,
        ),
        "m2": MemoryEntry(
            milestone_id="m2",
            title="Results",
            summary="Parent summary",
            artifacts=[],
            tainted=False,
        ),
        "m3": MemoryEntry(
            milestone_id="m3",
            title="Unrelated",
            summary="private-sibling-summary",
            artifacts=[],
            tainted=True,
        ),
    }
    grandparent = _milestone("m1", status=MilestoneStatus.PASSED)
    parent = _milestone("m2", dependencies=("m1",), status=MilestoneStatus.PASSED)
    sibling = _milestone("m3", status=MilestoneStatus.PASSED)
    target = _milestone("m4", dependencies=("m2",))
    model = ScriptedLlm(text("No exit"))

    outcome = await _attempt(
        model, store, ToolRegistry(), grandparent, parent, sibling, target, memory=memory
    )

    assert not outcome.tainted
    assert _brief(model) == {
        "milestone": target.spec.model_dump(mode="json"),
        "inputs": [
            {"id": "m1", "title": "Sources", "summary": "Grandparent summary"},
            {"id": "m2", "title": "Results", "summary": "Parent summary"},
        ],
        "input_artifacts": ["m1/source.md"],
        "previous_feedback": "",
        "approved_action_results": [],
    }


async def test_only_granted_tools_are_declared(
    store: ArtifactStore, domain_tools: tuple[ToolRegistry, list[str]]
) -> None:
    registry, called = domain_tools
    model = ScriptedLlm(
        call(("hidden_lookup", {})),
        call(("finish_task", {"summary": "Done", "artifacts": []})),
    )

    outcome = await _attempt(model, store, registry, _milestone("m1", allowed=("lookup",)))

    assert outcome.status == OutcomeStatus.FINISHED
    assert called == []
    request = model.requests[0]
    names = {
        declaration.name
        for tool in request.config.tools or ()
        if isinstance(tool, types.Tool)
        for declaration in tool.function_declarations or ()
    }
    controls = {"read_artifact", "write_artifact", "finish_task", "report_blocked", "ask_user"}
    assert names == {"lookup", *controls}
    assert request.config.tool_config is not None
    assert request.config.tool_config.function_calling_config is not None
    assert (
        request.config.tool_config.function_calling_config.mode
        == types.FunctionCallingConfigMode.ANY
    )


async def test_budget_exhausted(
    store: ArtifactStore, domain_tools: tuple[ToolRegistry, list[str]]
) -> None:
    registry, called = domain_tools
    model = ScriptedLlm(*(call(("lookup", {"query": str(i)})) for i in range(3)))

    outcome = await _attempt(
        model,
        store,
        registry,
        _milestone("m1", allowed=("lookup",)),
        config=HarnessConfig(max_iterations=2, max_tool_calls=2),
    )

    assert outcome.status == OutcomeStatus.BUDGET_EXHAUSTED
    assert outcome.turns == len(model.requests) == 3
    assert outcome.tokens == 45
    assert called == ["lookup", "lookup"]


async def test_text_only_reply_is_no_finish(store: ArtifactStore) -> None:
    model = ScriptedLlm(text("The work is done"))

    outcome = await _attempt(model, store, ToolRegistry(), _milestone("m1"))

    assert outcome.status == OutcomeStatus.NO_FINISH
    assert outcome.turns == len(model.requests) == 1
    assert outcome.tokens == 15
    assert not outcome.summary


@pytest.mark.parametrize("failure", ["timeout", "model"])
async def test_timeout_and_model_error_become_error(
    store: ArtifactStore, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    config = HarnessConfig(milestone_timeout_s=42)
    if failure == "timeout":
        deadline = asyncio.timeout(None)

        def milestone_timeout(seconds: float) -> asyncio.Timeout:
            assert seconds == config.milestone_timeout_s
            return deadline

        async def blocked() -> str:
            """Wait for the attempt timeout."""
            deadline.reschedule(asyncio.get_running_loop().time())
            await asyncio.Event().wait()
            return "unreachable"

        monkeypatch.setattr("helios.worker.timeout", milestone_timeout)
        model = ScriptedLlm(call(("blocked", {})))
        registry = ToolRegistry(ToolSpec(blocked, Effect.READ))
        milestone = _milestone("m1", allowed=("blocked",))
        message, tokens = "timed out", 15
    else:
        model = ScriptedLlm(RuntimeError("provider unavailable"))
        registry = ToolRegistry()
        milestone = _milestone("m1")
        message, tokens = "provider unavailable", 0

    outcome = await _attempt(model, store, registry, milestone, config=config)

    assert outcome.status == OutcomeStatus.ERROR
    assert message in outcome.detail
    assert outcome.tokens == tokens


async def test_approval_stops_the_attempt(
    store: ArtifactStore, domain_tools: tuple[ToolRegistry, list[str]]
) -> None:
    registry, called = domain_tools
    args = {"body": "Draft for review"}
    model = ScriptedLlm(call(("publish", args)))

    outcome = await _attempt(model, store, registry, _milestone("m1", allowed=("publish",)))

    assert outcome.status == OutcomeStatus.NEEDS_APPROVAL
    assert outcome.turns == len(model.requests) == 1
    assert outcome.tokens == 15
    assert called == []
    assert outcome.pending is not None
    assert outcome.pending.args == args
    assert outcome.pending.action_id == action_id("r1", "m1", "publish", args)
    assert [entry.status for entry in outcome.ledger] == ["approval_required"]


async def test_retry_uses_feedback_and_next_model(store: ArtifactStore) -> None:
    previous = ScriptedLlm()
    retry = ScriptedLlm(call(("finish_task", {"summary": "Fixed", "artifacts": []})))
    router = Mock(side_effect=lambda role, attempt: [previous, retry][attempt - 1])
    milestone = _milestone(
        "m1", attempts=2, feedback="Check the dates", carryover=("Write approved by user",)
    )

    outcome = await run_worker(
        _run(milestone),
        "m1",
        {},
        registry=ToolRegistry(),
        store=store,
        router=router,
        config=HarnessConfig(),
    )

    assert outcome.status == OutcomeStatus.FINISHED
    router.assert_called_once_with("worker", 2)
    assert previous.requests == []
    brief = _brief(retry)
    assert brief["previous_feedback"] == "Check the dates"
    assert brief["approved_action_results"] == ["Write approved by user"]


async def test_taint_is_inherited_from_inputs(
    store: ArtifactStore, domain_tools: tuple[ToolRegistry, list[str]]
) -> None:
    registry, called = domain_tools
    parent = _milestone("m1", status=MilestoneStatus.PASSED)
    target = _milestone("m2", dependencies=("m1",), allowed=("save_draft",))
    memory = {
        "m1": MemoryEntry(
            milestone_id="m1", title="Source", summary="External source", artifacts=[], tainted=True
        )
    }
    model = ScriptedLlm(call(("save_draft", {"body": "Needs approval"})))

    outcome = await _attempt(model, store, registry, parent, target, memory=memory)

    assert outcome.status == OutcomeStatus.NEEDS_APPROVAL
    assert outcome.tainted
    assert outcome.pending is not None and outcome.pending.tool == "save_draft"
    assert len(model.requests) == 1
    assert called == []
