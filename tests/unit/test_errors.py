import json
from unittest.mock import Mock

import pytest
from google.adk.agents import LlmAgent
from google.adk.tools.tool_context import ToolContext

from helios.config import HarnessConfig
from helios.errors import HarnessFault, RecoverableFault, ToolArgumentError, classify
from helios.guard import AttemptGuard
from helios.models import Role
from helios.runtime import run_isolated
from helios.structured import RoleFailed
from helios.tools.control import control_tools
from helios.tools.registry import Effect, ToolRegistry, ToolSpec
from tests.e2e.test_success import _finish, _milestone, _pass, _plan, _state
from tests.support.harness import Harness, helios_metadata
from tests.support.scripted_llm import ScriptedLlm, call, text


@pytest.mark.parametrize(
    ("error", "from_provider", "family"),
    [
        (RuntimeError("503"), True, RecoverableFault),
        (ValueError("bad reply"), True, RecoverableFault),
        (TypeError("wrong call"), True, HarnessFault),
        (RuntimeError("unknown"), False, HarnessFault),
        (KeyError("tool"), False, HarnessFault),
        (TimeoutError("slow"), False, RecoverableFault),
        (ConnectionError("reset"), False, RecoverableFault),
        (RoleFailed("planner", tokens=3), False, RecoverableFault),
    ],
)
def test_classify_is_strict_outside_the_provider(
    error: Exception, from_provider: bool, family: type[Exception]
) -> None:
    assert isinstance(classify(error, from_provider=from_provider), family)


def test_known_families_pass_through_unchanged() -> None:
    fault = RoleFailed("planner", tokens=3)
    assert classify(fault) is fault
    assert issubclass(ToolArgumentError, ValueError)


async def test_isolated_run_raises_bugs_and_returns_provider_errors() -> None:
    def agent(error: Exception) -> LlmAgent:
        return LlmAgent(name="probe", model=ScriptedLlm(error))

    outage = await run_isolated(agent(RuntimeError("provider down")), "hi", max_llm_calls=1)
    assert outage.error == "RuntimeError: provider down"
    with pytest.raises(HarnessFault, match="TypeError: bad adapter"):
        await run_isolated(agent(TypeError("bad adapter")), "hi", max_llm_calls=1)


async def test_harness_fault_fails_the_run_without_a_retry() -> None:
    harness = Harness(planner=[_plan(_milestone("m1"))])
    route = harness.route

    def broken(role: Role, attempt: int) -> object:
        if role == "worker":
            raise KeyError("no worker model configured")
        return route(role, attempt)

    harness.agent.router = broken  # type: ignore[assignment]
    events = await harness.run("Prepare a report")

    final = _state(events[-1])
    assert final.status == "failed" and final.replans == 0
    assert final.failure.startswith("harness fault: KeyError")
    assert [helios_metadata(event)["type"] for event in events].count("milestone_started") == 1


async def test_planner_configuration_error_is_reported_as_a_fault() -> None:
    harness = Harness()
    harness.agent.router = Mock(side_effect=KeyError("planner"))

    events = await harness.run("Prepare a report")

    assert _state(events[-1]).failure.startswith("harness fault: KeyError")


async def test_wrong_argument_types_are_the_models_mistake() -> None:
    """A model that sends null for a list must get another turn. It must not stop the run."""
    harness = Harness(
        planner=[_plan(_milestone("m1"))],
        workers={
            "m1": [call(("finish_task", {"summary": "ok", "artifacts": None})), _finish("Done")]
        },
        verifier=[_pass()],
        synthesizer=[text("Done")],
    )
    events = await harness.run("Prepare a report")

    assert _state(events[-1]).status == "succeeded"
    assert "artifacts must be a list" in harness.workers["m1"].seen_text()


async def test_control_tools_reject_non_string_artifact_names() -> None:
    tools = {
        tool.__name__: tool
        for tool in control_tools(
            _milestone("m1"), AttemptGuard(HarnessConfig()), Mock(), "m1.a1", {}
        )
    }
    reply = await tools["finish_task"](
        summary="ok", artifacts=[{"name": "x"}], tool_context=Mock(spec=ToolContext)
    )
    assert json.dumps(reply["errors"]) == '["artifacts must contain only names"]'


@pytest.mark.parametrize("name", ["finish_task", "report_blocked", "write_artifact"])
def test_every_control_tool_name_is_reserved(name: str) -> None:
    async def tool() -> None:
        """Shadow a control tool."""

    tool.__name__ = name
    with pytest.raises(ValueError, match="reserved"):
        ToolRegistry(ToolSpec(tool, Effect.READ))
