import os
from collections.abc import Awaitable, Callable, Mapping
from typing import Any
from unittest.mock import Mock

import pytest
from google.adk.agents import LlmAgent, RunConfig
from google.adk.agents.callback_context import CallbackContext
from google.adk.artifacts import InMemoryArtifactService
from google.adk.events import EventActions
from google.adk.models import LlmRequest
from google.adk.tools import ToolContext

from helios.artifacts import ArtifactStore
from helios.config import HarnessConfig
from helios.contracts import ArtifactRef, MilestoneSpec, OutcomeStatus, WorkerOutcome
from helios.guard import AttemptGuard
from helios.tools.control import control_tools
from tests.contract.test_adk_contract import drive
from tests.support.scripted_llm import ScriptedLlm, call

Tool = Callable[..., Awaitable[dict[str, Any]]]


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


def _tools(
    guard: AttemptGuard,
    store: ArtifactStore,
    expected: tuple[str, ...] = ("report.md",),
    inputs: Mapping[str, ArtifactRef] | None = None,
) -> dict[str, Tool]:
    spec = MilestoneSpec(
        id="m2",
        title="Write a report",
        objective="Summarize the results",
        depends_on=["m1"],
        allowed_tools=[],
        expected_artifacts=list(expected),
        acceptance_criteria=[],
    )
    return {
        tool.__name__: tool for tool in control_tools(spec, guard, store, "m2.a1", inputs or {})
    }


def _agent(model: ScriptedLlm, guard: AttemptGuard, tools: dict[str, Tool]) -> LlmAgent:
    return LlmAgent(
        name="worker",
        model=model,
        tools=list(tools.values()),
        before_model_callback=guard.before_model,
        after_model_callback=guard.after_model,
    )


async def test_finish_accepts_and_ends_the_loop(store: ArtifactStore) -> None:
    guard = AttemptGuard(HarnessConfig(max_iterations=1), tainted=True)
    model = ScriptedLlm(
        call(("write_artifact", {"name": "report.md", "content": "Full report"})),
        call(("finish_task", {"summary": "Report complete", "artifacts": ["report.md"]})),
    )

    events = await drive(
        _agent(model, guard, _tools(guard, store)), run_config=RunConfig(max_llm_calls=2)
    )

    assert len(model.requests) == 2
    assert events[-1].actions.skip_summarization
    assert guard.outcome is not None
    assert guard.outcome.status == OutcomeStatus.FINISHED
    assert guard.outcome.summary == "Report complete"
    assert guard.outcome.tainted
    assert len(guard.outcome.artifacts) == 1
    assert await store.get(guard.outcome.artifacts[0]) == "Full report"
    assert guard.tool_calls == 0


@pytest.mark.parametrize(
    ("summary", "artifacts", "parallel", "errors"),
    [
        (" \t", ["report.md"], False, ["summary must not be blank"]),
        ("x" * 101, ["report.md"], False, ["summary exceeds the limit of 100 characters"]),
        ("done", ["report.md", "extra.md"], False, ["artifact 'extra.md' has not been written"]),
        ("done", [], False, ["missing expected artifact 'report.md'"]),
        ("done", ["report.md"], True, ["finish_task must be the only tool call in its turn"]),
        (
            " " * 101,
            ["extra.md"],
            True,
            [
                "finish_task must be the only tool call in its turn",
                "summary must not be blank",
                "summary exceeds the limit of 100 characters",
                "artifact 'extra.md' has not been written",
                "missing expected artifact 'report.md'",
            ],
        ),
    ],
    ids=["blank", "long", "unwritten", "missing", "parallel", "all-reasons"],
)
async def test_finish_rejections(
    store: ArtifactStore, summary: str, artifacts: list[str], parallel: bool, errors: list[str]
) -> None:
    guard = AttemptGuard(HarnessConfig(max_summary_chars=100))
    tools = _tools(guard, store)
    await tools["write_artifact"](name="report.md", content="Written")
    calls = [("finish_task", {"summary": summary, "artifacts": artifacts})]
    if parallel:
        calls.append(("read_artifact", {"name": "report.md", "offset": 0}))
    guard.after_model(callback_context=Mock(spec=CallbackContext), llm_response=call(*calls))
    context = Mock(spec=ToolContext, actions=EventActions())

    result = await tools["finish_task"](summary=summary, artifacts=artifacts, tool_context=context)

    assert result == {"status": "rejected", "errors": errors}
    assert guard.outcome is None
    assert not context.actions.skip_summarization


async def test_rejected_finish_can_be_corrected(store: ArtifactStore) -> None:
    guard = AttemptGuard(HarnessConfig())
    finish = ("finish_task", {"summary": "Report done", "artifacts": ["report.md"]})
    model = ScriptedLlm(
        call(("write_artifact", {"name": "report.md", "content": "Written"}), finish),
        call(finish),
    )

    await drive(_agent(model, guard, _tools(guard, store)))

    assert len(model.requests) == 2
    assert "rejected" in model.seen_text()
    assert "finish_task must be the only tool call" in model.seen_text()
    assert guard.outcome is not None
    assert guard.outcome.status == OutcomeStatus.FINISHED


async def test_report_blocked_ends_the_loop(store: ArtifactStore) -> None:
    guard = AttemptGuard(HarnessConfig())
    model = ScriptedLlm(call(("report_blocked", {"reason": "The source is unavailable"})))

    events = await drive(_agent(model, guard, _tools(guard, store)))

    assert len(model.requests) == 1
    assert events[-1].actions.skip_summarization
    assert guard.outcome is not None
    assert guard.outcome.status == OutcomeStatus.BLOCKED
    assert guard.outcome.detail == "The source is unavailable"


async def test_write_only_expected_names(store: ArtifactStore) -> None:
    guard = AttemptGuard(HarnessConfig())
    spill = await store.put("m2.a1.obs", "report.md", "Spilled report")
    guard.artifacts[spill.name] = spill
    tools = _tools(guard, store)

    invalid = await tools["write_artifact"](name="m1/report.md", content="Invalid")
    assert invalid["status"] == "error"
    assert "m1/report.md" in invalid["error"]
    assert (await tools["read_artifact"](name="m1/report.md", offset=0))["status"] == "error"

    context = Mock(spec=ToolContext, actions=EventActions())
    result = await tools["finish_task"](
        summary="done", artifacts=["report.md"], tool_context=context
    )
    assert result == {"status": "rejected", "errors": ["artifact 'report.md' has not been written"]}

    assert (await tools["write_artifact"](name="report.md", content="Written"))["status"] == "ok"
    assert (await tools["read_artifact"](name="report.md", offset=0))["content"] == "Written"
    assert (await tools["read_artifact"](name="obs/report.md", offset=0))[
        "content"
    ] == "Spilled report"


async def test_read_pages_inputs_and_spilled_results(store: ArtifactStore) -> None:
    guard = AttemptGuard(HarnessConfig(max_observation_chars=200))
    prior_text = "αβγ" * 100
    prior = await store.put("m1.a1", "source.md", prior_text)
    spill_text = "spilled data " * 25
    tools = _tools(guard, store, inputs={"m1/source.md": prior})
    spill = await store.put("m2.a1.obs", "call1.txt", spill_text)
    guard.artifacts[spill.name] = spill

    for name, data in [("m1/source.md", prior_text), ("call1.txt", spill_text)]:
        page = await tools["read_artifact"](name=name, offset=15)
        assert page == {
            "status": "ok",
            "content": data[15:215],
            "offset": 15,
            "total_chars": len(data),
            "next_offset": 215,
        }
        tail = await tools["read_artifact"](name=name, offset=page["next_offset"])
        assert tail["content"] == data[215:]
        assert tail["next_offset"] is None

    assert (await tools["read_artifact"](name="unknown.md", offset=0))["status"] == "error"
    assert (await tools["read_artifact"](name="m1/source.md", offset=-1))["status"] == "error"
    assert guard.tool_calls == 0


@pytest.mark.parametrize("ended", [False, True], ids=["closing", "ended"])
async def test_artifact_tools_denied_when_attempt_is_over(
    store: ArtifactStore, ended: bool
) -> None:
    guard = AttemptGuard(HarnessConfig(max_iterations=1))
    prior = await store.put("m1.a1", "source.md", "source")
    tools = _tools(guard, store, inputs={"m1/source.md": prior})
    if ended:
        guard.finish(WorkerOutcome(status=OutcomeStatus.BLOCKED, detail="blocked"))
    else:
        for _ in range(2):
            guard.before_model(
                callback_context=Mock(spec=CallbackContext), llm_request=LlmRequest()
            )
        assert guard.closing
        assert guard.outcome is None

    assert (await tools["write_artifact"](name="report.md", content="denied"))["status"] == "denied"
    assert (await tools["read_artifact"](name="m1/source.md", offset=0))["status"] == "denied"
    assert guard.tool_calls == 0
