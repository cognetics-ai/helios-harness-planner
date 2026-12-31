import asyncio
import json
import os
from contextlib import aclosing
from time import monotonic

import pytest
from google.adk.events import Event

from helios.config import HarnessConfig
from helios.contracts import Judgement, VerifierReport
from helios.tools.registry import Effect, ToolRegistry, ToolSpec
from tests.e2e.test_success import _answer, _finish, _milestone, _pass, _plan, _state
from tests.support.harness import Harness, helios_metadata
from tests.support.scripted_llm import ScriptedLlm, Turn, call, text


@pytest.fixture(autouse=True)
def clear_helios_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ:
        if name.upper().startswith("HELIOS_"):
            monkeypatch.delenv(name)


def _blocked(reason: str) -> Turn:
    return call(("report_blocked", {"reason": reason}))


def _rejection(reason: str) -> Turn:
    return text(
        VerifierReport(
            judgements=[Judgement(criterion_id="c1", passed=False, evidence=reason)],
            feedback="Revise the work",
        ).model_dump_json()
    )


def _prompt(model: ScriptedLlm, request: int) -> str:
    return "\n".join(
        part.text
        for content in model.requests[request].contents
        for part in content.parts or ()
        if part.text is not None
    )


def _starts(events: list[Event]) -> list[tuple[str, int]]:
    starts = []
    for event in events:
        metadata = helios_metadata(event)
        if metadata["type"] == "milestone_started":
            mid = metadata["milestone_id"]
            starts.append((mid, _state(event).milestones[mid].attempts))
    return starts


@pytest.mark.parametrize(
    "verifier_error", [False, True], ids=["rejected-verdict", "verifier-error"]
)
async def test_gate_failure_retries_with_feedback_then_replans(verifier_error: bool) -> None:
    reason = "The evidence is unavailable"
    verdict = RuntimeError(reason) if verifier_error else _rejection(reason)
    harness = Harness(
        planner=[_plan(_milestone("m1")), _plan(_milestone("m2"))],
        workers={
            "m1": [_finish("Original report"), _finish("Revised report")],
            "m2": [_finish("New approach")],
        },
        verifier=[verdict, verdict, _pass()],
        synthesizer=[text("Completed after replan")],
        config=HarnessConfig(max_attempts=2, max_replans=1),
    )

    events = await harness.run("Prepare the report")

    assert _state(events[-1]).status == "succeeded"
    assert _starts(events) == [("m1", 1), ("m1", 2), ("m2", 1)]
    assert [attempt for role, attempt in harness.routes if role == "worker"] == [1, 2, 1]
    assert reason in json.loads(_prompt(harness.workers["m1"], 1))["previous_feedback"]
    assert "<failure>\nm1:" in _prompt(harness.planner, 1)
    assert reason in _prompt(harness.planner, 1)
    expected_tokens = 105 if verifier_error else 135
    assert _state(events[-1]).tokens == expected_tokens


async def test_budget_exhaustion_replans_without_a_retry() -> None:
    called: list[str] = []

    async def collect(query: str) -> str:
        """Collect local evidence."""
        called.append(query)
        return query

    harness = Harness(
        planner=[_plan(_milestone("m1", tool="collect")), _plan(_milestone("m2"))],
        workers={
            "m1": [call(("collect", {"query": "first"})), call(("collect", {"query": "too late"}))],
            "m2": [_finish("Split the work")],
        },
        verifier=[_pass()],
        synthesizer=[text("Completed after split")],
        registry=ToolRegistry(ToolSpec(collect, Effect.READ)),
        config=HarnessConfig(max_iterations=1, max_attempts=3, max_replans=1),
    )

    events = await harness.run("Verify the evidence")

    assert _state(events[-1]).status == "succeeded"
    assert _starts(events) == [("m1", 1), ("m2", 1)]
    assert called == ["first"]
    assert any(helios_metadata(event).get("outcome") == "budget_exhausted" for event in events)
    replan = _prompt(harness.planner, 1)
    assert "<failure>\nm1:" in replan
    assert "budget" in replan.lower()


async def test_blocked_replans_with_the_reason() -> None:
    reason = "The source is inaccessible"
    harness = Harness(
        planner=[_plan(_milestone("m1")), _plan(_milestone("m2"))],
        workers={"m1": [_blocked(reason)], "m2": [_finish("Used another source")]},
        verifier=[_pass()],
        synthesizer=[text("Alternate source verified")],
    )

    events = await harness.run("Check a source")

    assert _state(events[-1]).status == "succeeded"
    assert _starts(events) == [("m1", 1), ("m2", 1)]
    assert f"<failure>\nm1: {reason}\n</failure>" in _prompt(harness.planner, 1)


async def test_passed_work_survives_a_replan() -> None:
    harness = Harness(
        planner=[_plan(_milestone("m1"), _milestone("m2", "m1")), _plan(_milestone("m3", "m1"))],
        workers={
            "m1": [_finish("Verified source")],
            "m2": [_blocked("Approach failed")],
            "m3": [_finish("New approach succeeded")],
        },
        verifier=[_pass(), _pass()],
        synthesizer=[text("Completed with the original source")],
    )

    events = await harness.run("Verify the report")

    assert _state(events[-1]).status == "succeeded"
    assert _starts(events) == [("m1", 1), ("m2", 1), ("m3", 1)]
    assert _state(events[-1]).retired_ids == ["m2"]
    assert "Verified source" in _prompt(harness.planner, 1)
    assert json.loads(_prompt(harness.workers["m3"], 0))["inputs"] == [
        {"id": "m1", "title": "Milestone m1", "summary": "Verified source"}
    ]
    assert set((await harness.session()).state["harness:global_memory"]) == {"m1", "m3"}


async def test_independent_branch_finishes_before_replanning() -> None:
    started, release, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def collect() -> str:
        """Wait for the independent branch to be released."""
        started.set()
        try:
            await release.wait()
            return "source"
        finally:
            stopped.set()

    harness = Harness(
        planner=[
            _plan(_milestone("m1"), _milestone("m2", tool="collect")),
            _plan(_milestone("m3", "m2")),
        ],
        workers={
            "m1": [_blocked("Cannot continue")],
            "m2": [call(("collect", {})), _finish("Independent branch passed")],
            "m3": [_finish("Joined result")],
        },
        verifier=[_pass(), _pass()],
        synthesizer=[text("Independent work retained")],
        registry=ToolRegistry(ToolSpec(collect, Effect.READ)),
        config=HarnessConfig(max_parallel=2),
    )

    async with aclosing(harness.stream("Check both sources")) as events:
        results = []
        async for event in events:
            results.append(event)
            metadata = helios_metadata(event)
            if metadata["type"] == "milestone_result" and metadata["milestone_id"] == "m1":
                await asyncio.wait_for(started.wait(), timeout=5)
                assert len(harness.planner.requests) == 1
                assert not stopped.is_set()
                release.set()

    assert _state(results[-1]).status == "succeeded"
    assert stopped.is_set()
    assert "Independent branch passed" in _prompt(harness.planner, 1)
    assert _starts(results) == [("m1", 1), ("m2", 1), ("m3", 1)]


async def test_run_fails_after_max_replans() -> None:
    reason = "No authoritative source exists"
    harness = Harness(
        planner=[_plan(_milestone("m1")), _plan(_milestone("m2"))],
        workers={"m1": [_blocked("First approach failed")], "m2": [_blocked(reason)]},
        config=HarnessConfig(max_replans=1),
    )

    events = await harness.run("Check the sources")

    state = _state(events[-1])
    assert state.status == "failed"
    assert state.replans == 1
    assert _answer(events[-1]) == f"Run failed: m2: {reason}"
    assert len(harness.planner.requests) == 2
    assert harness.synthesizer.requests == []


@pytest.mark.parametrize("stage", ["planner", "worker", "synthesizer"])
async def test_token_budget_stops_the_run(stage: str) -> None:
    if stage == "planner":
        harness = Harness(
            planner=[_plan(direct_answer="No budget left")], config=HarnessConfig(max_run_tokens=15)
        )
        expected_tokens = 15
    else:
        expected_tokens = 45 if stage == "worker" else 60
        harness = Harness(
            planner=[_plan(_milestone("m1"))],
            workers={"m1": [_finish("Verified work")]},
            verifier=[_pass()],
            synthesizer=[text("A completed answer")],
            config=HarnessConfig(max_run_tokens=expected_tokens),
        )

    events = await harness.run("Check a source")

    assert _state(events[-1]).status == "failed"
    assert _state(events[-1]).tokens == expected_tokens
    assert "token budget" in _answer(events[-1]).lower()
    assert len(harness.synthesizer.requests) == (1 if stage == "synthesizer" else 0)
    if stage == "worker":
        assert "m1" in (await harness.session()).state["harness:global_memory"]


async def test_time_budget_stops_a_hanging_run() -> None:
    started, stopped = asyncio.Event(), asyncio.Event()

    async def collect() -> str:
        """Wait indefinitely for unavailable data."""
        started.set()
        try:
            await asyncio.Event().wait()
            return "unreachable"
        finally:
            stopped.set()

    budget = 0.3
    harness = Harness(
        planner=[_plan(_milestone("m1", tool="collect"))],
        workers={"m1": [call(("collect", {}))]},
        registry=ToolRegistry(ToolSpec(collect, Effect.READ)),
        config=HarnessConfig(max_run_seconds=budget, milestone_timeout_s=60, tool_timeout_s=60),
    )

    began = monotonic()
    events = await asyncio.wait_for(harness.run("Collect a source"), timeout=0.9)
    elapsed = monotonic() - began

    assert started.is_set() and stopped.is_set()
    assert budget <= elapsed < budget + 0.4
    assert _state(events[-1]).status == "failed"
    assert _state(events[-1]).active_seconds >= budget
    assert "time budget" in _answer(events[-1]).lower()


@pytest.mark.parametrize("role", ["planner", "synthesizer"])
async def test_planner_and_synthesizer_failure_fail_the_run(role: str) -> None:
    config = HarnessConfig(max_repairs=0)
    if role == "planner":
        harness = Harness(planner=[text("invalid draft")], config=config)
        expected_tokens = 15
    else:
        harness = Harness(
            planner=[_plan(_milestone("m1"))],
            workers={"m1": [_finish("Verified work")]},
            verifier=[_pass()],
            synthesizer=[text("  ")],
            config=config,
        )
        expected_tokens = 60

    events = await harness.run("Check the source")

    assert _state(events[-1]).status == "failed"
    assert _state(events[-1]).tokens == expected_tokens
    assert _answer(events[-1]).startswith(f"Run failed: {role}")
    assert all(_state(event).status != "succeeded" for event in events)


async def test_closing_the_stream_cancels_workers() -> None:
    started, stopped = asyncio.Event(), asyncio.Event()
    tool_task: asyncio.Task[object] | None = None

    async def collect() -> str:
        """Wait until the consumer closes the stream."""
        nonlocal tool_task
        tool_task = asyncio.current_task()
        started.set()
        try:
            await asyncio.Event().wait()
            return "unreachable"
        finally:
            stopped.set()

    harness = Harness(
        planner=[_plan(_milestone("m1", tool="collect"), _milestone("m2"))],
        workers={"m1": [call(("collect", {}))]},
        registry=ToolRegistry(ToolSpec(collect, Effect.READ)),
        config=HarnessConfig(max_parallel=2),
    )

    async with aclosing(harness.stream("Run both milestones")) as events:
        async for event in events:
            if helios_metadata(event).get("milestone_id") == "m2":
                await asyncio.wait_for(started.wait(), timeout=5)
                break

    assert stopped.is_set()
    assert tool_task is not None and tool_task.done()
    assert [role for role, _ in harness.routes] == ["planner", "worker"]
