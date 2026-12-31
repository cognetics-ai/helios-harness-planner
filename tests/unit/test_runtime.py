import asyncio
from pathlib import Path

import pytest
from google.adk.agents import LlmAgent
from google.adk.models import LlmResponse
from google.adk.runners import Runner
from google.genai import types

from helios.runtime import run_isolated
from tests.support.scripted_llm import ScriptedLlm, Turn, call, text


def lookup(query: str) -> dict[str, str]:
    """Return an observation for the requested query."""
    return {"observation": f"lookup result for {query}"}


async def test_returns_final_text_and_tokens() -> None:
    answer = LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part(text="Internal reasoning", thought=True),
                types.Part(text="The report "),
                types.Part(text="is ready."),
            ],
        ),
        usage_metadata=types.GenerateContentResponseUsageMetadata(total_token_count=23),
    )
    model = ScriptedLlm(call(("lookup", {"query": "report"})), answer)
    agent = LlmAgent(name="worker", model=model, tools=[lookup])

    result = await run_isolated(agent, "Find the report", max_llm_calls=2)

    assert len(model.requests) == 2
    assert result.text == "The report is ready."
    assert result.tokens == 38
    assert result.error is None


@pytest.mark.parametrize(
    ("turns", "limit", "message", "tokens", "requests"),
    [
        pytest.param(
            [RuntimeError("model unavailable")], 2, "model unavailable", 0, 1, id="exception"
        ),
        pytest.param(
            [call(("lookup", {"query": "report"})), text("unused")],
            1,
            "LlmCallsLimitExceededError",
            15,
            1,
            id="call-limit",
        ),
        pytest.param(
            [
                LlmResponse(
                    error_code="provider_error",
                    error_message="provider stopped",
                    usage_metadata=types.GenerateContentResponseUsageMetadata(total_token_count=7),
                )
            ],
            2,
            "provider_error: provider stopped",
            7,
            1,
            id="error-event",
        ),
        pytest.param(
            [LlmResponse(error_code="provider_error")], 2, "provider_error", 0, 1, id="code-only"
        ),
    ],
)
async def test_errors_are_returned_not_raised(
    turns: list[Turn], limit: int, message: str, tokens: int, requests: int
) -> None:
    model = ScriptedLlm(*turns)
    agent = LlmAgent(name="worker", model=model, tools=[lookup])

    result = await run_isolated(agent, "Find the report", max_llm_calls=limit)

    assert result.error is not None
    assert message in result.error
    assert result.tokens == tokens
    assert len(model.requests) == requests


async def test_cancellation_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    started = asyncio.Event()
    stopped = asyncio.Event()
    release = asyncio.Event()
    closed: list[Runner] = []
    original_close = Runner.close

    async def close(runner: Runner) -> None:
        await original_close(runner)
        closed.append(runner)

    async def wait_for_release() -> dict[str, str]:
        """Wait for a signal from the test."""
        started.set()
        try:
            await release.wait()
        finally:
            stopped.set()
        return {"status": "released"}

    monkeypatch.setattr(Runner, "close", close)
    agent = LlmAgent(
        name="worker", model=ScriptedLlm(call(("wait_for_release", {}))), tools=[wait_for_release]
    )
    task = asyncio.create_task(run_isolated(agent, "Wait", max_llm_calls=2))

    try:
        await asyncio.wait_for(started.wait(), timeout=5)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert stopped.is_set()
    assert len(closed) == 1


async def test_two_runs_share_nothing() -> None:
    first = ScriptedLlm(call(("lookup", {"query": "first-only-query"})), text("first-only-answer"))
    second = ScriptedLlm(text("second answer"))

    first_result = await run_isolated(
        LlmAgent(name="worker", model=first, tools=[lookup]), "first-only-input", max_llm_calls=2
    )
    second_result = await run_isolated(
        LlmAgent(name="worker", model=second), "second input", max_llm_calls=2
    )

    assert first_result.text == "first-only-answer"
    assert first_result.error is None
    assert "lookup result for first-only-query" in first.seen_text()
    assert second_result.text == "second answer"
    assert second_result.error is None
    assert "second input" in second.seen_text()
    assert "first-only" not in second.seen_text()


def test_only_runtime_builds_a_nested_runner() -> None:
    source = Path(__file__).resolve().parents[2] / "src" / "helios"
    users = {
        path.relative_to(source).as_posix()
        for path in source.rglob("*.py")
        if "Runner(" in path.read_text(encoding="utf-8")
    }

    assert "runtime.py" in users
    assert users <= {"runtime.py", "service.py"}
