import asyncio
import json
import os
from contextlib import aclosing

import pytest
from google.adk.events import Event

from helios.config import HarnessConfig
from helios.contracts import (
    Criterion,
    Judgement,
    MilestoneSpec,
    PlanDraft,
    RunState,
    VerifierReport,
)
from helios.tools.registry import Effect, ToolRegistry, ToolSpec
from tests.support.harness import Harness, helios_metadata
from tests.support.scripted_llm import Turn, call, text

_RAW_OBSERVATION = "RAW-COLLECTION-OBSERVATION-ONLY"
_FINAL_ANSWER = "The report is supported by two sources."


@pytest.fixture(autouse=True)
def clear_helios_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ:
        if name.upper().startswith("HELIOS_"):
            monkeypatch.delenv(name)


def _milestone(mid: str, *depends_on: str, tool: str | None = None) -> MilestoneSpec:
    return MilestoneSpec(
        id=mid,
        title=f"Milestone {mid}",
        objective="Verify the supporting material",
        depends_on=list(depends_on),
        allowed_tools=[tool] if tool is not None else [],
        expected_artifacts=[],
        acceptance_criteria=[
            Criterion(
                id="c1", kind="semantic", description="Work supported", artifact=None, expected=None
            )
        ],
    )


def _plan(*milestones: MilestoneSpec, direct_answer: str | None = None) -> Turn:
    return text(
        PlanDraft(
            direct_answer=direct_answer, assumptions=[], milestones=list(milestones)
        ).model_dump_json()
    )


def _finish(summary: str) -> Turn:
    return call(("finish_task", {"summary": summary, "artifacts": []}))


def _pass() -> Turn:
    return text(
        VerifierReport(
            judgements=[
                Judgement(criterion_id="c1", passed=True, evidence="Supported by the summary")
            ],
            feedback="",
        ).model_dump_json()
    )


def _state(event: Event) -> RunState:
    return RunState.model_validate(event.actions.state_delta["harness:run"])


def _answer(event: Event) -> str:
    assert event.content is not None
    return "".join(part.text for part in event.content.parts or () if part.text is not None)


@pytest.fixture
def two_steps() -> Harness:
    async def collect() -> str:
        """Collect local supporting evidence."""
        return _RAW_OBSERVATION

    return Harness(
        planner=[_plan(_milestone("m1", tool="collect"), _milestone("m2", "m1"))],
        workers={
            "m1": [call(("collect", {})), _finish("Collected two sources")],
            "m2": [_finish("Verified the report")],
        },
        verifier=[_pass(), _pass()],
        synthesizer=[text(_FINAL_ANSWER)],
        registry=ToolRegistry(ToolSpec(collect, Effect.READ)),
    )


async def test_two_step_run_succeeds(two_steps: Harness) -> None:
    events = await two_steps.run("Prepare a supported report")

    assert [helios_metadata(event)["type"] for event in events] == [
        "run_started",
        "plan_committed",
        "milestone_started",
        "milestone_result",
        "milestone_started",
        "milestone_result",
        "run_settled",
        "run_finished",
    ]
    assert [
        helios_metadata(event)["milestone_id"]
        for event in events
        if "milestone_id" in helios_metadata(event)
    ] == ["m1", "m1", "m2", "m2"]
    assert [
        helios_metadata(event)["milestones"]
        for event in events
        if helios_metadata(event)["type"] == "plan_committed"
    ] == [["m1", "m2"]]
    state = _state(events[-1])
    assert state.status == "succeeded"
    assert state.final_answer == _answer(events[-1]) == _FINAL_ANSWER
    assert state.tokens == 105
    assert all(
        event.author == two_steps.agent.name and event.invocation_id == events[0].invocation_id
        for event in events
    )
    assert [helios_metadata(event)["status"] for event in events] == [
        _state(event).status.value for event in events
    ]
    assert all(events[index].content is None for index in range(len(events) - 1))


async def test_direct_answer_skips_execution() -> None:
    harness = Harness(planner=[_plan(direct_answer="Hello from the planner")])

    events = await harness.run("Say hello")

    assert [helios_metadata(event)["type"] for event in events] == [
        "run_started",
        "plan_committed",
        "run_finished",
    ]
    assert _answer(events[-1]) == "Hello from the planner"
    assert _state(events[-1]).milestones == {}
    assert harness.routes == [("planner", 1)]


async def test_observations_never_leave_their_milestone(two_steps: Harness) -> None:
    events = await two_steps.run("Prepare a supported report")

    assert _state(events[-1]).status == "succeeded"
    assert _RAW_OBSERVATION in two_steps.workers["m1"].seen_text()
    for model in (
        two_steps.workers["m2"],
        two_steps.planner,
        two_steps.verifier,
        two_steps.synthesizer,
    ):
        assert _RAW_OBSERVATION not in model.seen_text()
    assert _RAW_OBSERVATION not in (await two_steps.session()).model_dump_json()


async def test_memory_is_committed_with_the_pass(two_steps: Harness) -> None:
    events = await two_steps.run("Prepare a supported report")

    for index, event in enumerate(events):
        metadata = helios_metadata(event)
        if metadata["type"] != "milestone_result":
            continue
        mid = metadata["milestone_id"]
        delta = event.actions.state_delta
        assert _state(event).milestones[mid].status == "passed"
        assert delta["harness:global_memory"][mid]["milestone_id"] == mid
        assert delta["harness:global_memory"][mid]["summary"]
        assert all(
            mid not in prior.actions.state_delta.get("harness:global_memory", {})
            for prior in events[:index]
        )

    session = await two_steps.session()
    assert set(session.state["harness:global_memory"]) == {"m1", "m2"}


async def test_independent_milestones_run_in_parallel_up_to_the_limit() -> None:
    active = peak = 0
    wave_started = asyncio.Event()
    release = asyncio.Event()

    async def collect(label: str) -> str:
        """Hold a local lookup until the test releases the current wave."""
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 3:
            wave_started.set()
        try:
            await release.wait()
            return label
        finally:
            active -= 1

    ids = [f"m{i}" for i in range(1, 6)]
    harness = Harness(
        planner=[_plan(*(_milestone(mid, tool="collect") for mid in ids))],
        workers={mid: [call(("collect", {"label": mid})), _finish(f"Done {mid}")] for mid in ids},
        verifier=[_pass() for _ in ids],
        synthesizer=[text("All five checked")],
        registry=ToolRegistry(ToolSpec(collect, Effect.READ)),
        config=HarnessConfig(max_parallel=3),
    )
    task = asyncio.create_task(harness.run("Check five independent sources"))
    try:
        await asyncio.wait_for(wave_started.wait(), timeout=5)
        state = RunState.model_validate((await harness.session()).state["harness:run"])
        assert [mid for mid in ids if state.milestones[mid].status == "running"] == ids[:3]
    finally:
        release.set()
        events = await asyncio.wait_for(task, timeout=5)

    assert peak == 3 and active == 0
    assert _state(events[-1]).status == "succeeded"
    stored_memory = (await harness.session()).state["harness:global_memory"]
    assert {mid: entry["summary"] for mid, entry in stored_memory.items()} == {
        mid: f"Done {mid}" for mid in ids
    }


async def test_every_commit_happens_before_its_work(two_steps: Harness) -> None:
    seen = []
    async with aclosing(two_steps.stream("Prepare a supported report")) as stream:
        async for event in stream:
            metadata = helios_metadata(event)
            if metadata["type"] != "milestone_started":
                continue
            mid = metadata["milestone_id"]
            await asyncio.sleep(0)
            assert two_steps.workers[mid].requests == []
            persisted = RunState.model_validate((await two_steps.session()).state["harness:run"])
            assert persisted.milestones[mid].status == "running"
            seen.append(mid)

    assert seen == ["m1", "m2"]
    assert all(model.requests for model in two_steps.workers.values())


@pytest.mark.parametrize("max_history", [0, 1])
async def test_history_reaches_the_next_plan(max_history: int) -> None:
    first_goal, first_answer = "g" * 1001, "a" * 2001
    harness = Harness(
        planner=[_plan(direct_answer=first_answer), _plan(direct_answer="Next answer")],
        config=HarnessConfig(max_history=max_history),
    )

    first = await harness.run(first_goal)
    second = await harness.run("Second goal")

    assert _state(first[-1]).run_id != _state(second[-1]).run_id
    request = harness.planner.requests[1].contents[0]
    assert request.parts is not None and request.parts[0].text is not None
    prompt = request.parts[0].text
    history = json.loads(prompt.split("<history>\n", 1)[1].split("\n</history>", 1)[0])
    assert history == (
        [{"goal": first_goal[:1000], "answer": first_answer[:2000]}] if max_history else []
    )
    assert (await harness.session()).state["harness:history"] == (
        [{"goal": "Second goal", "answer": "Next answer", "tainted": False}] if max_history else []
    )


async def test_planning_failure_reports_failed_run() -> None:
    harness = Harness(planner=[text("invalid planning reply")], config=HarnessConfig(max_repairs=0))

    events = await harness.run("Plan a report")

    assert [helios_metadata(event)["type"] for event in events] == ["run_started", "run_finished"]
    state = _state(events[-1])
    assert state.status == "failed" and state.tokens == 15
    assert _answer(events[-1]).startswith("Run failed:")
    assert state.failure in _answer(events[-1])
    assert events[-1].actions.state_delta["harness:history"][-1]["answer"] == _answer(events[-1])
