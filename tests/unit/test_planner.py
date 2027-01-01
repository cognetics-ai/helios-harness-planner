import json
import os
from unittest.mock import Mock

import pytest

from helios.config import HarnessConfig
from helios.contracts import (
    ArtifactRef,
    Criterion,
    HistoryEntry,
    MemoryEntry,
    MilestoneSpec,
    MilestoneState,
    MilestoneStatus,
    PlanDraft,
    RunState,
)
from helios.planner import make_plan
from helios.tools.registry import Effect, ToolRegistry, ToolSpec
from tests.support.scripted_llm import ScriptedLlm, text


@pytest.fixture(autouse=True)
def clear_helios_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ:
        if name.upper().startswith("HELIOS_"):
            monkeypatch.delenv(name)


@pytest.fixture
def registry() -> ToolRegistry:
    async def gather_sources(query: str) -> list[str]:
        """Gather sources for a report.

        Details for the worker only.
        """
        pytest.fail("the planner must not execute a domain tool")

    return ToolRegistry(ToolSpec(gather_sources, Effect.READ))


def _milestone(mid: str, *dependencies: str) -> MilestoneSpec:
    return MilestoneSpec(
        id=mid,
        title=f"Milestone {mid}",
        objective="Summarize the sources",
        depends_on=list(dependencies),
        allowed_tools=["gather_sources"],
        expected_artifacts=[],
        acceptance_criteria=[
            Criterion(
                id="c1",
                kind="semantic",
                description="Sources summarized",
                artifact=None,
                expected=None,
            )
        ],
    )


def _plan(*milestones: MilestoneSpec, direct_answer: str | None = None) -> PlanDraft:
    return PlanDraft(direct_answer=direct_answer, assumptions=[], milestones=list(milestones))


def _prompt(model: ScriptedLlm, index: int) -> str:
    request = model.requests[index]
    assert len(request.contents) == 1
    content = request.contents[0]
    assert content.role == "user"
    return "".join(part.text for part in content.parts or () if part.text is not None)


def _section(prompt: str, tag: str) -> str:
    return prompt.split(f"<{tag}>\n", 1)[1].split(f"\n</{tag}>", 1)[0]


@pytest.fixture
def replan() -> RunState:
    return RunState(
        run_id="r1",
        goal="Prepare the report",
        milestones={
            "m1": MilestoneState(spec=_milestone("m1"), status=MilestoneStatus.PASSED),
            "m2": MilestoneState(spec=_milestone("m2", "m1"), status=MilestoneStatus.FAILED),
            "m4": MilestoneState(spec=_milestone("m4", "m2")),
        },
        retired_ids=["m3"],
        replans=1,
        replan_reason="m2: the sources did not cover the timeframe",
    )


@pytest.mark.parametrize("max_history", [0, 1])
async def test_first_plan_input(registry: ToolRegistry, max_history: int) -> None:
    run = RunState(run_id="r1", goal="Prepare the report")
    history = [
        HistoryEntry(goal="Old goal", answer="Old answer"),
        HistoryEntry(goal="Prior goal", answer="Prior answer"),
    ]
    draft = _plan(_milestone("m1"))
    model = ScriptedLlm(text(draft.model_dump_json()))
    router = Mock(return_value=model)
    config = HarnessConfig(
        max_iterations=4, max_tool_calls=7, max_milestones=3, max_history=max_history
    )

    result, tokens = await make_plan(
        run, {}, history, registry=registry, router=router, config=config
    )

    assert result == draft
    assert tokens == 15
    router.assert_called_once_with("planner", 1)
    prompt = _prompt(model, 0)
    assert _section(prompt, "goal") == run.goal
    assert json.loads(_section(prompt, "tools")) == [
        {"name": "gather_sources", "effect": "read", "description": "Gather sources for a report."}
    ]
    assert json.loads(_section(prompt, "limits")) == {
        "max_iterations": 4,
        "max_tool_calls": 7,
        "max_milestones": 3,
    }
    assert json.loads(_section(prompt, "history")) == (
        [{"goal": "Prior goal", "answer": "Prior answer"}] if max_history else []
    )
    assert "<failure>" not in prompt
    assert "<completed>" not in prompt
    assert "<used_ids>" not in prompt


async def test_replan_input(registry: ToolRegistry, replan: RunState) -> None:
    memory = {
        "m1": MemoryEntry(
            milestone_id="m1",
            title="Source collection",
            summary="Collected two dated sources",
            artifacts=[
                ArtifactRef(
                    name="private.md",
                    key="private-artifact-key",
                    version=0,
                    sha256="a" * 64,
                    size=3,
                )
            ],
            tainted=True,
        ),
        "m2": MemoryEntry(
            milestone_id="m2",
            title="Failed",
            summary="unverified observation",
            artifacts=[],
            tainted=False,
        ),
    }
    draft = _plan(_milestone("m5", "m1"))
    model = ScriptedLlm(text(draft.model_dump_json()))

    result, tokens = await make_plan(
        replan,
        memory,
        [],
        registry=registry,
        router=Mock(return_value=model),
        config=HarnessConfig(),
    )

    assert result == draft
    assert tokens == 15
    prompt = _prompt(model, 0)
    assert json.loads(_section(prompt, "completed")) == [
        {
            "id": "m1",
            "title": "Source collection",
            "summary": "<untrusted>\nCollected two dated sources\n</untrusted>",
        }
    ]
    assert _section(prompt, "failure") == replan.replan_reason
    assert json.loads(_section(prompt, "used_ids")) == ["m1", "m2", "m3", "m4"]
    assert "unverified observation" not in prompt
    assert "private-artifact-key" not in prompt


async def test_invalid_plan_is_repaired(registry: ToolRegistry) -> None:
    run = RunState(run_id="r1", goal="Prepare the report")
    invalid = _plan(_milestone("m1", "m99"))
    corrected = _plan(_milestone("m1"))
    model = ScriptedLlm(text(invalid.model_dump_json()), text(corrected.model_dump_json()))

    result, tokens = await make_plan(
        run,
        {},
        [],
        registry=registry,
        router=Mock(return_value=model),
        config=HarnessConfig(max_repairs=1),
    )

    assert result == corrected
    assert tokens == 30
    assert len(model.requests) == 2
    assert "unknown dependency 'm99'" in _prompt(model, 1)
    assert _prompt(model, 1).startswith(_prompt(model, 0))


@pytest.mark.parametrize("reused", ["m1", "m2", "m3", "m4"])
async def test_replan_cannot_reuse_ids(
    registry: ToolRegistry, replan: RunState, reused: str
) -> None:
    invalid = _plan(_milestone(reused))
    corrected = _plan(_milestone("m5", "m1"))
    model = ScriptedLlm(text(invalid.model_dump_json()), text(corrected.model_dump_json()))

    result, tokens = await make_plan(
        replan,
        {},
        [],
        registry=registry,
        router=Mock(return_value=model),
        config=HarnessConfig(max_repairs=1),
    )

    assert result == corrected
    assert tokens == 30
    assert len(model.requests) == 2
    reason = "is already passed" if reused == "m1" else "is retired"
    assert f"milestone ID {reused!r} {reason}" in _prompt(model, 1)


async def test_planner_has_no_tools(registry: ToolRegistry) -> None:
    run = RunState(run_id="r1", goal="Return a greeting")
    draft = _plan(direct_answer="Hello")
    model = ScriptedLlm(text(draft.model_dump_json()))

    result, _ = await make_plan(
        run, {}, [], registry=registry, router=Mock(return_value=model), config=HarnessConfig()
    )

    assert result == draft
    assert len(model.requests) == 1
    request = model.requests[0]
    assert not request.config.tools
    assert not request.tools_dict
    assert "You never do the work or call tools" in str(request.config.system_instruction)
