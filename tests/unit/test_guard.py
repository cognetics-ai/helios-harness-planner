import os
from hashlib import sha256
from unittest.mock import Mock

import pytest
from google.adk.agents import LlmAgent, RunConfig
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest
from google.adk.tools import ToolContext
from google.genai import types

from helios.config import HarnessConfig
from helios.contracts import OutcomeStatus, WorkerOutcome
from helios.guard import AttemptGuard
from tests.contract.test_adk_contract import drive
from tests.support.scripted_llm import ScriptedLlm, call, text

_NOTICE = "Budget used. Call finish_task or report_blocked now."


@pytest.fixture(autouse=True)
def clear_helios_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ:
        if name.upper().startswith("HELIOS_"):
            monkeypatch.delenv(name)


def _worker(guard: AttemptGuard, model: ScriptedLlm, observations: list[str]) -> LlmAgent:
    async def lookup(query: str) -> dict[str, str]:
        """Look up a value by query."""
        denial = guard.admit("lookup", sha256(query.encode("utf-8")).hexdigest())
        if denial is not None:
            observations.append("denied")
            return {"status": "denied", "error": denial}
        observations.append("ok")
        return {"status": "ok", "value": query}

    async def finish_task(summary: str, tool_context: ToolContext) -> dict[str, str]:
        """Finish the attempt with a summary."""
        guard.finish(WorkerOutcome(status=OutcomeStatus.FINISHED, summary=summary))
        tool_context.actions.skip_summarization = True
        return {"status": "ok"}

    async def report_blocked(reason: str, tool_context: ToolContext) -> dict[str, str]:
        """Finish a blocked attempt with the reason."""
        guard.finish(WorkerOutcome(status=OutcomeStatus.BLOCKED, detail=reason))
        tool_context.actions.skip_summarization = True
        return {"status": "ok"}

    return LlmAgent(
        name="worker",
        model=model,
        instruction=lambda _ctx: "Use the available tools.",
        tools=[lookup, finish_task, report_blocked],
        before_model_callback=guard.before_model,
        after_model_callback=guard.after_model,
        generate_content_config=types.GenerateContentConfig(
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.ANY
                )
            )
        ),
    )


def _declared_names(request: LlmRequest) -> set[str | None]:
    return {
        declaration.name
        for tool in request.config.tools or ()
        if isinstance(tool, types.Tool)
        for declaration in tool.function_declarations or ()
    }


async def test_closing_turn_declares_only_exit_tools() -> None:
    config = HarnessConfig(max_iterations=2)
    guard = AttemptGuard(config)
    model = ScriptedLlm(
        call(("lookup", {"query": "first"})),
        call(("lookup", {"query": "second"})),
        call(("finish_task", {"summary": "done"})),
    )
    observations: list[str] = []

    await drive(
        _worker(guard, model, observations),
        run_config=RunConfig(max_llm_calls=config.max_iterations + 1),
    )

    assert len(model.requests) == config.max_iterations + 1
    for request in model.requests[: config.max_iterations]:
        assert _declared_names(request) == {"lookup", "finish_task", "report_blocked"}
        assert _NOTICE not in str(request.config.system_instruction)

    closing = model.requests[config.max_iterations]
    assert _declared_names(closing) == {"finish_task", "report_blocked"}
    assert "Use the available tools." in str(closing.config.system_instruction)
    assert _NOTICE in str(closing.config.system_instruction)
    assert observations == ["ok", "ok"]
    assert guard.outcome is not None
    assert guard.outcome.status == OutcomeStatus.FINISHED


async def test_loop_stops_after_the_closing_turn() -> None:
    config = HarnessConfig(max_iterations=2)
    guard = AttemptGuard(config)
    model = ScriptedLlm(*(call(("lookup", {"query": str(i)})) for i in range(3)))
    observations: list[str] = []

    events = await drive(
        _worker(guard, model, observations),
        run_config=RunConfig(max_llm_calls=config.max_iterations + 1),
    )

    assert len(model.requests) == guard.turns == config.max_iterations + 1
    assert guard.outcome is not None
    assert guard.outcome.status == OutcomeStatus.BUDGET_EXHAUSTED
    assert observations.count("ok") == config.max_iterations
    assert events[-1].content is not None
    assert any(part.text == "[halted by harness]" for part in events[-1].content.parts or ())


async def test_parallel_calls_count_individually() -> None:
    guard = AttemptGuard(HarnessConfig(max_iterations=2, max_tool_calls=5))
    model = ScriptedLlm(
        call(*(("lookup", {"query": str(i)}) for i in range(9))),
        call(("finish_task", {"summary": "done"})),
    )
    observations: list[str] = []

    await drive(_worker(guard, model, observations), run_config=RunConfig(max_llm_calls=3))

    assert observations.count("ok") == 5
    assert observations.count("denied") == 4
    assert guard.tool_calls == 9


def test_identical_calls_are_denied_after_the_limit() -> None:
    guard = AttemptGuard(HarnessConfig(max_tool_calls=5, max_identical_calls=2))

    assert guard.admit("lookup", "hash-a") is None
    assert guard.admit("lookup", "hash-a") is None
    assert guard.admit("lookup", "hash-a") is not None
    assert guard.admit("lookup", "hash-b") is None
    assert guard.admit("other", "hash-a") is None
    assert guard.admit("lookup", "hash-c") is not None
    assert guard.tool_calls == 6


def test_first_outcome_wins() -> None:
    guard = AttemptGuard(HarnessConfig())
    first = WorkerOutcome(status=OutcomeStatus.BLOCKED, detail="needs a later run")
    guard.finish(first)
    guard.finish(WorkerOutcome(status=OutcomeStatus.FINISHED, summary="later"))

    assert guard.outcome is first
    assert guard.admit("lookup", "hash-a") is not None
    assert guard.tool_calls == 1


def test_after_model_counts_calls_in_turn() -> None:
    guard = AttemptGuard(HarnessConfig())
    callback_context = Mock(spec=CallbackContext)
    complete = call(("lookup", {"query": "a"}), ("lookup", {"query": "b"}), ("finish_task", {}))
    partial = call(("lookup", {"query": "fragment"})).model_copy(update={"partial": True})

    guard.after_model(callback_context=callback_context, llm_response=complete)
    assert guard.calls_in_turn == 3
    guard.after_model(callback_context=callback_context, llm_response=partial)
    assert guard.calls_in_turn == 3
    guard.after_model(callback_context=callback_context, llm_response=text("done"))
    assert guard.calls_in_turn == 0
    assert guard.tool_calls == 0
