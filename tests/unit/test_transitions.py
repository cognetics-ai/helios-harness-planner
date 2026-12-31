from collections.abc import Callable
from typing import Literal

import pytest
from pydantic import BaseModel

from helios.contracts import (
    ApprovalRecord,
    GateDecision,
    MilestoneSpec,
    MilestoneState,
    MilestoneStatus,
    OutcomeStatus,
    PendingAction,
    PlanDraft,
    RunState,
    RunStatus,
    WorkerOutcome,
)
from helios.transitions import (
    IllegalTransition,
    apply_plan,
    apply_result,
    decide,
    fail,
    recover,
    settle,
    start_attempt,
)


def _spec(mid: str, *dependencies: str) -> MilestoneSpec:
    return MilestoneSpec(
        id=mid,
        title=mid,
        objective="Complete the milestone",
        depends_on=list(dependencies),
        allowed_tools=[],
        expected_artifacts=[],
        acceptance_criteria=[],
    )


def _run(status: RunStatus, *milestones: MilestoneState, **fields: object) -> RunState:
    return RunState.model_validate(
        {
            "run_id": "run-1",
            "goal": "Complete the plan",
            "status": status,
            "milestones": {m.spec.id: m for m in milestones},
            **fields,
        }
    )


def _action(mid: str) -> PendingAction:
    return PendingAction(
        action_id=f"action-{mid}",
        milestone_id=mid,
        tool="write",
        args={"items": ["report"]},
        reason="Confirm the write",
    )


def _approval(mid: str, decision: Literal["approved", "denied"] = "approved") -> ApprovalRecord:
    return ApprovalRecord(
        action_id=f"action-{mid}",
        tool="write",
        args_sha256="a" * 64,
        decision=decision,
        actor="user",
    )


@pytest.mark.parametrize(
    ("outcome_status", "gate_passed", "attempts", "status", "feedback"),
    [
        (OutcomeStatus.FINISHED, True, 2, MilestoneStatus.PASSED, ""),
        (OutcomeStatus.FINISHED, False, 1, MilestoneStatus.PENDING, "gate feedback"),
        (OutcomeStatus.FINISHED, False, 2, MilestoneStatus.FAILED, "gate feedback"),
        (OutcomeStatus.NO_FINISH, None, 1, MilestoneStatus.PENDING, "worker detail"),
        (OutcomeStatus.NO_FINISH, None, 2, MilestoneStatus.FAILED, "worker detail"),
        (OutcomeStatus.ERROR, None, 1, MilestoneStatus.PENDING, "worker detail"),
        (OutcomeStatus.ERROR, None, 2, MilestoneStatus.FAILED, "worker detail"),
        (OutcomeStatus.BUDGET_EXHAUSTED, None, 1, MilestoneStatus.FAILED, "worker detail"),
        (OutcomeStatus.BLOCKED, None, 1, MilestoneStatus.FAILED, "worker detail"),
        (
            OutcomeStatus.NEEDS_APPROVAL,
            None,
            2,
            MilestoneStatus.AWAITING_APPROVAL,
            "prior feedback",
        ),
    ],
)
def test_apply_result_table(
    outcome_status: OutcomeStatus,
    gate_passed: bool | None,
    attempts: int,
    status: MilestoneStatus,
    feedback: str,
) -> None:
    milestone = MilestoneState(
        spec=_spec("m1"),
        status=MilestoneStatus.RUNNING,
        attempts=attempts,
        feedback="prior feedback",
        carryover=["carry this"],
    )
    run = _run(RunStatus.EXECUTING, milestone, tokens=11)
    pending = _action("m1") if outcome_status == OutcomeStatus.NEEDS_APPROVAL else None
    outcome = WorkerOutcome(
        status=outcome_status, tokens=7, pending=pending, detail="worker detail"
    )
    gate = (
        GateDecision(passed=gate_passed, judgements=[], feedback="gate feedback", tokens=5)
        if gate_passed is not None
        else None
    )

    updated = apply_result(run, "m1", outcome, gate, max_attempts=2)

    result = updated.milestones["m1"]
    assert updated.status == RunStatus.EXECUTING
    assert updated.tokens == 18 + (gate.tokens if gate else 0)
    assert result.status == status
    assert result.feedback == feedback
    assert result.carryover == ([] if status == MilestoneStatus.PASSED else ["carry this"])
    assert result.attempts == attempts - (pending is not None)
    assert result.pending == pending


@pytest.mark.parametrize(
    ("statuses", "replans", "status"),
    [
        ((MilestoneStatus.FAILED, MilestoneStatus.AWAITING_APPROVAL), 0, RunStatus.PAUSED),
        ((MilestoneStatus.FAILED, MilestoneStatus.FAILED), 0, RunStatus.PLANNING),
        ((MilestoneStatus.PASSED, MilestoneStatus.FAILED), 1, RunStatus.FAILED),
        ((MilestoneStatus.PASSED, MilestoneStatus.PASSED), 0, RunStatus.SYNTHESIZING),
    ],
)
def test_settle_table(
    statuses: tuple[MilestoneStatus, MilestoneStatus], replans: int, status: RunStatus
) -> None:
    first = MilestoneState(spec=_spec("m2"), status=statuses[0], feedback="first failure")
    second = MilestoneState(
        spec=_spec("m1"),
        status=statuses[1],
        feedback="second failure",
        pending=_action("m1") if statuses[1] == MilestoneStatus.AWAITING_APPROVAL else None,
    )
    run = _run(RunStatus.EXECUTING, first, second, replans=replans)

    updated = settle(run, max_replans=1)

    assert updated.status == status
    assert updated.replans == replans + (status == RunStatus.PLANNING)
    if status == RunStatus.PLANNING:
        assert updated.replan_reason == "m2: first failure; m1: second failure"
    else:
        assert updated.replan_reason == ""


@pytest.mark.parametrize(
    ("first_status", "second_status", "message"),
    [
        (MilestoneStatus.PENDING, MilestoneStatus.PENDING, "deadlock"),
        (MilestoneStatus.RUNNING, MilestoneStatus.FAILED, "running"),
    ],
)
def test_settle_raises_on_deadlock_or_running(
    first_status: MilestoneStatus, second_status: MilestoneStatus, message: str
) -> None:
    run = _run(
        RunStatus.EXECUTING,
        MilestoneState(spec=_spec("m1", "m2"), status=first_status),
        MilestoneState(spec=_spec("m2", "m1"), status=second_status),
    )

    with pytest.raises(IllegalTransition, match=message):
        settle(run, max_replans=1)


def test_apply_plan_keeps_passed_and_retires_the_rest() -> None:
    passed = MilestoneState(spec=_spec("m2"), status=MilestoneStatus.PASSED, attempts=1)
    run = _run(
        RunStatus.PLANNING,
        MilestoneState(spec=_spec("m3"), status=MilestoneStatus.FAILED),
        passed,
        MilestoneState(spec=_spec("m4", "m3")),
        retired_ids=["m1"],
        replans=1,
        replan_reason="m3: failed",
    )
    new_spec = _spec("m5", "m2")
    draft = PlanDraft(direct_answer=None, assumptions=[], milestones=[new_spec])

    updated = apply_plan(run, draft)

    assert updated.status == RunStatus.EXECUTING
    assert list(updated.milestones) == ["m2", "m5"]
    assert updated.milestones["m2"] == passed
    assert updated.milestones["m5"] == MilestoneState(spec=new_spec)
    assert updated.retired_ids == ["m1", "m3", "m4"]
    assert updated.replans == 1
    assert updated.replan_reason == ""


def test_direct_answer_succeeds_immediately() -> None:
    run = _run(RunStatus.PLANNING)
    draft = PlanDraft(direct_answer="The report is ready", assumptions=[], milestones=[])

    updated = apply_plan(run, draft)

    assert updated.status == RunStatus.SUCCEEDED
    assert updated.final_answer == "The report is ready"
    assert updated.milestones == {}


def test_decide_records_approval_and_resumes_when_none_pending() -> None:
    run = _run(
        RunStatus.PAUSED,
        MilestoneState(
            spec=_spec("m1"),
            status=MilestoneStatus.AWAITING_APPROVAL,
            carryover=["prior note"],
            pending=_action("m1"),
        ),
        MilestoneState(
            spec=_spec("m2"), status=MilestoneStatus.AWAITING_APPROVAL, pending=_action("m2")
        ),
    )
    approved, denied = _approval("m1"), _approval("m2", "denied")

    after_approval = decide(run, approved, "Write approved")

    assert after_approval.status == RunStatus.PAUSED
    assert after_approval.approvals == [approved]
    assert after_approval.milestones["m1"].pending is None
    assert after_approval.milestones["m1"].carryover == ["prior note", "Write approved"]
    assert after_approval.milestones["m1"].status == MilestoneStatus.PENDING
    assert after_approval.milestones["m2"].pending == _action("m2")

    after_denial = decide(after_approval, denied, "Write denied")

    assert after_denial.status == RunStatus.EXECUTING
    assert after_denial.approvals == [approved, denied]
    assert after_denial.milestones["m2"].pending is None
    assert after_denial.milestones["m2"].carryover == ["Write denied"]
    assert after_denial.milestones["m2"].status == MilestoneStatus.PENDING


@pytest.mark.parametrize("attempts", [1, 2])
def test_recover_counts_the_lost_attempt(attempts: int) -> None:
    passed = MilestoneState(spec=_spec("m2"), status=MilestoneStatus.PASSED, attempts=1)
    run = _run(
        RunStatus.EXECUTING,
        MilestoneState(spec=_spec("m1"), status=MilestoneStatus.RUNNING, attempts=attempts),
        passed,
    )

    updated = recover(run, max_attempts=2)

    milestone = updated.milestones["m1"]
    assert milestone.attempts == attempts
    assert milestone.status == (
        MilestoneStatus.PENDING if attempts == 1 else MilestoneStatus.FAILED
    )
    assert updated.milestones["m2"] == passed
    assert updated.status == RunStatus.EXECUTING


def test_inputs_are_never_mutated() -> None:
    planning = _run(RunStatus.PLANNING)
    draft = PlanDraft(direct_answer=None, assumptions=[], milestones=[_spec("m1")])
    executing = _run(RunStatus.EXECUTING, MilestoneState(spec=_spec("m1")))
    running = _run(
        RunStatus.EXECUTING,
        MilestoneState(spec=_spec("m1"), status=MilestoneStatus.RUNNING, attempts=1),
    )
    passed = _run(
        RunStatus.EXECUTING, MilestoneState(spec=_spec("m1"), status=MilestoneStatus.PASSED)
    )
    paused = _run(
        RunStatus.PAUSED,
        MilestoneState(
            spec=_spec("m1"), status=MilestoneStatus.AWAITING_APPROVAL, pending=_action("m1")
        ),
    )
    finished = WorkerOutcome(status=OutcomeStatus.FINISHED)
    gate = GateDecision(passed=True, judgements=[], feedback="ok")
    waiting = WorkerOutcome(status=OutcomeStatus.NEEDS_APPROVAL, pending=_action("m1"))
    record = _approval("m1")
    calls: list[tuple[Callable[[], RunState], tuple[BaseModel, ...]]] = [
        (lambda: apply_plan(planning, draft), (planning, draft)),
        (lambda: start_attempt(executing, "m1"), (executing,)),
        (
            lambda: apply_result(running, "m1", finished, gate, max_attempts=2),
            (running, finished, gate),
        ),
        (lambda: apply_result(running, "m1", waiting, None, max_attempts=2), (running, waiting)),
        (lambda: settle(passed, max_replans=2), (passed,)),
        (lambda: decide(paused, record, "approved"), (paused, record)),
        (lambda: recover(running, max_attempts=2), (running,)),
        (lambda: fail(executing, "cancelled"), (executing,)),
    ]

    for transition, inputs in calls:
        before = [item.model_dump() for item in inputs]
        updated = transition()
        assert [item.model_dump() for item in inputs] == before

        updated.retired_ids.append("m9")
        updated.milestones["m1"].spec.allowed_tools.append("write")
        if pending := updated.milestones["m1"].pending:
            pending.args["items"].append("copy only")
        if updated.approvals:
            updated.approvals[0].actor = "copy only"
        assert [item.model_dump() for item in inputs] == before

    attempt = start_attempt(executing, "m1").milestones["m1"]
    assert attempt.status == MilestoneStatus.RUNNING
    assert attempt.attempts == 1
    failed = fail(executing, "cancelled")
    assert failed.status == RunStatus.FAILED
    assert failed.failure == "cancelled"


@pytest.mark.parametrize(
    "transition",
    [
        pytest.param(
            lambda run: apply_plan(
                run, PlanDraft(direct_answer="Done", assumptions=[], milestones=[])
            ),
            id="apply-plan",
        ),
        pytest.param(lambda run: start_attempt(run, "m1"), id="start-attempt"),
        pytest.param(
            lambda run: apply_result(
                run, "m1", WorkerOutcome(status=OutcomeStatus.ERROR), None, max_attempts=2
            ),
            id="apply-result",
        ),
        pytest.param(lambda run: settle(run, max_replans=2), id="settle"),
        pytest.param(lambda run: decide(run, _approval("m1"), "approved"), id="decide"),
    ],
)
def test_illegal_transitions_raise(transition: Callable[[RunState], RunState]) -> None:
    with pytest.raises(IllegalTransition, match="succeeded"):
        transition(_run(RunStatus.SUCCEEDED, MilestoneState(spec=_spec("m1"))))
