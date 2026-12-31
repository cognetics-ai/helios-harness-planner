import os
from contextlib import aclosing
from uuid import uuid4

import pytest
from apps.helios_app.tools import demo_registry
from google.adk.artifacts import InMemoryArtifactService
from google.adk.sessions import InMemorySessionService

from helios.app import build_app
from helios.contracts import MilestoneStatus, RunState, RunStatus
from helios.service import HarnessEvent, HarnessService

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY is required"),
]

_USER = "live-evaluation"
_TWO_STEP_GOAL = (
    "Make a plan with exactly two milestones and no direct answer. In the first milestone, "
    "call calculate on (8 + 5) * 3 and record the result. The second milestone must depend on "
    "the first. In it, use the verified result from the first milestone and call calculate to "
    "add 7. Return the final result as a single integer with no explanation."
)


@pytest.fixture
def live_service(request: pytest.FixtureRequest) -> HarnessService:
    if request.config.getoption("-m") != "live":
        pytest.skip("select the live suite explicitly with -m live")
    return HarnessService(
        build_app(registry=demo_registry()),
        session_service=InMemorySessionService(),
        artifact_service=InMemoryArtifactService(),
    )


async def _run(service: HarnessService, goal: str) -> tuple[RunState, list[HarnessEvent]]:
    session = {"user_id": _USER, "session_id": uuid4().hex}
    async with aclosing(service.start(goal=goal, **session)) as stream:
        events = [event async for event in stream]
    state = await service.state(**session)
    assert state is not None, "the run did not persist any state"
    return state, events


async def test_live_smoke(live_service: HarnessService) -> None:
    trivial, trivial_events = await _run(live_service, "Reply with exactly the word READY.")
    assert trivial_events[-1].type == "run_finished"
    assert trivial.status == RunStatus.SUCCEEDED, trivial.failure
    assert trivial.final_answer.strip() == "READY"

    two_step, step_events = await _run(live_service, _TWO_STEP_GOAL)
    assert step_events[-1].type == "run_finished"
    assert two_step.status == RunStatus.SUCCEEDED, two_step.failure
    assert two_step.final_answer.strip() == "46"
    assert len(two_step.milestones) == 2
    (first,) = (
        milestone for milestone in two_step.milestones.values() if not milestone.spec.depends_on
    )
    (second,) = (milestone for milestone in two_step.milestones.values() if milestone is not first)
    assert second.spec.depends_on == [first.spec.id]
    assert first.status == second.status == MilestoneStatus.PASSED
    results = [event for event in step_events if event.type == "milestone_result"]
    assert [event.data["milestone_id"] for event in results] == [first.spec.id, second.spec.id]
    assert all(event.data["tool_calls"] >= 1 for event in results)


_GOLDEN_GOALS = (
    ("Reply with exactly the lowercase word helios.", "helios"),
    ("What is 12 + 15? Reply with a single integer.", "27"),
    ("What is 17 minus 51? Reply with a single integer.", "-34"),
    ("How many characters are in the word 'milestone'? Reply with a single integer.", "9"),
    ("Reverse the letters in 'stressed'. Reply with just the reversed word.", "desserts"),
    (
        "Sort 'pear, apple, lime' alphabetically. "
        "Reply with the words joined by commas, no spaces.",
        "apple,lime,pear",
    ),
    (
        "Replace each vowel in 'react' with an underscore. Reply with just the transformed word.",
        "r__ct",
    ),
    (
        "Make one milestone that calls calculate on 72 / (2 + 4). "
        "Reply with the result as an integer.",
        "12",
    ),
    (
        "Make one milestone that calls calculate on (14 - 20) * 3. "
        "Reply with the result as an integer.",
        "-18",
    ),
    (_TWO_STEP_GOAL, "46"),
)


async def test_live_golden_set(live_service: HarnessService) -> None:
    tokens = replans = attempt_budget_exhaustions = run_budget_exhaustions = 0
    failures = []
    for case, (goal, expected) in enumerate(_GOLDEN_GOALS, start=1):
        state, events = await _run(live_service, goal)
        tokens += state.tokens
        replans += state.replans
        attempt_budget_exhaustions += sum(
            event.data.get("outcome") == "budget_exhausted" for event in events
        )
        run_budget_exhaustions += state.failure in {
            "run time budget exhausted",
            "run token budget exhausted",
        }
        if (
            not events
            or events[-1].type != "run_finished"
            or state.status != RunStatus.SUCCEEDED
            or state.final_answer.strip() != expected
        ):
            failures.append(
                f"case {case}: expected {expected!r}, got {state.final_answer!r} "
                f"(status={state.status}, failure={state.failure!r})"
            )

    total = len(_GOLDEN_GOALS)
    passed = total - len(failures)
    print(
        f"Live golden set: success_rate={passed / total:.0%} ({passed}/{total}), "
        f"tokens={tokens}, replans={replans}, "
        f"attempt_budget_exhaustions={attempt_budget_exhaustions}, "
        f"run_budget_exhaustions={run_budget_exhaustions}"
    )
    assert not failures, "\n".join(failures)
