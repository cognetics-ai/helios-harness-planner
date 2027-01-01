"""Pure transitions for run and milestone state."""

from helios.contracts import (
    ApprovalRecord,
    ArtifactRef,
    Clarification,
    Decision,
    GateDecision,
    MilestoneState,
    MilestoneStatus,
    OutcomeStatus,
    PendingAction,
    PlanDraft,
    RunState,
    RunStatus,
    WorkerOutcome,
)


class IllegalTransition(ValueError):
    """The current state does not allow the requested transition."""


def _require_run_status(run: RunState, status: RunStatus) -> None:
    if run.status != status:
        raise IllegalTransition(f"expected run status {status}, got {run.status}")


def _require_milestone(run: RunState, milestone_id: str, status: MilestoneStatus) -> MilestoneState:
    milestone = run.milestones.get(milestone_id)
    if milestone is None:
        raise IllegalTransition(f"unknown milestone {milestone_id!r}")
    if milestone.status != status:
        raise IllegalTransition(
            f"milestone {milestone_id!r} must be {status}, got {milestone.status}"
        )
    return milestone


def _dependencies_passed(run: RunState, milestone: MilestoneState) -> bool:
    return all(
        mid in run.milestones and run.milestones[mid].status == MilestoneStatus.PASSED
        for mid in milestone.spec.depends_on
    )


def apply_plan(run: RunState, draft: PlanDraft) -> RunState:
    _require_run_status(run, RunStatus.PLANNING)
    if draft.clarifying_question is not None:
        raise IllegalTransition("a question is not a plan")
    updated = run.model_copy(deep=True)
    if draft.direct_answer is not None:
        if draft.milestones:
            raise IllegalTransition("a direct answer cannot accompany milestones")
        updated.status = RunStatus.SUCCEEDED
        updated.final_answer = draft.direct_answer
        return updated
    if not draft.milestones:
        raise IllegalTransition("a plan without a direct answer requires milestones")

    kept: dict[str, MilestoneState] = {}
    for mid, milestone in updated.milestones.items():
        if milestone.status == MilestoneStatus.PASSED:
            kept[mid] = milestone
        else:
            updated.retired_ids.append(mid)
    kept.update(
        {spec.id: MilestoneState(spec=spec.model_copy(deep=True)) for spec in draft.milestones}
    )
    # The planner read summaries and failures. If any came from a tainted attempt, so did this plan.
    updated.plan_tainted |= any(milestone.tainted for milestone in updated.milestones.values())
    updated.milestones = kept
    updated.status = RunStatus.EXECUTING
    updated.replan_reason = ""
    return updated


def start_attempt(run: RunState, milestone_id: str) -> RunState:
    _require_run_status(run, RunStatus.EXECUTING)
    milestone = _require_milestone(run, milestone_id, MilestoneStatus.PENDING)
    if not _dependencies_passed(run, milestone):
        raise IllegalTransition(
            f"milestone {milestone_id!r} has dependencies that have yet to pass"
        )

    updated = run.model_copy(deep=True)
    milestone = updated.milestones[milestone_id]
    milestone.status = MilestoneStatus.RUNNING
    milestone.attempts += 1
    return updated


def conflicts(run: RunState, decisions: list[Decision]) -> list[Decision]:
    """Return the standing decisions that the given ones contradict."""
    proposed = {item.key: item.value for item in decisions}
    return [item for item in run.decisions if proposed.get(item.key, item.value) != item.value]


def apply_result(
    run: RunState,
    milestone_id: str,
    outcome: WorkerOutcome,
    gate: GateDecision | None,
    *,
    max_attempts: int,
) -> RunState:
    _require_run_status(run, RunStatus.EXECUTING)
    _require_milestone(run, milestone_id, MilestoneStatus.RUNNING)

    updated = run.model_copy(deep=True)
    updated.tokens += outcome.tokens + (gate.tokens if gate is not None else 0)
    milestone = updated.milestones[milestone_id]
    milestone.tainted |= outcome.tainted
    retry_status = (
        MilestoneStatus.PENDING if milestone.attempts < max_attempts else MilestoneStatus.FAILED
    )

    if outcome.status == OutcomeStatus.FINISHED:
        if gate is None:
            raise IllegalTransition("a finished outcome requires a gate decision")
        if gate.passed:
            milestone.status = MilestoneStatus.PASSED
            milestone.feedback = ""
            milestone.carryover.clear()
            milestone.carried_artifacts.clear()
            known = {item.key for item in updated.decisions}
            updated.decisions.extend(
                item.model_copy(deep=True) for item in outcome.decisions if item.key not in known
            )
        else:
            milestone.status = retry_status
            milestone.feedback = gate.feedback
    elif outcome.status == OutcomeStatus.NEEDS_APPROVAL:
        if outcome.pending is None:
            raise IllegalTransition("an approval outcome requires a pending action")
        milestone.status = MilestoneStatus.AWAITING_APPROVAL
        milestone.pending = outcome.pending.model_copy(deep=True)
        milestone.attempts -= 1
    elif outcome.status == OutcomeStatus.NEEDS_INPUT:
        if not outcome.question:
            raise IllegalTransition("an input outcome requires a question")
        milestone.status = MilestoneStatus.AWAITING_INPUT
        milestone.question = outcome.question
        milestone.attempts -= 1
        updated.questions_asked += 1
    else:
        retryable = outcome.status in (OutcomeStatus.NO_FINISH, OutcomeStatus.ERROR)
        milestone.status = retry_status if retryable else MilestoneStatus.FAILED
        milestone.feedback = outcome.detail

    return updated


def settle(run: RunState, *, max_replans: int) -> RunState:
    _require_run_status(run, RunStatus.EXECUTING)
    milestones = run.milestones.values()
    if any(m.status == MilestoneStatus.RUNNING for m in milestones):
        raise IllegalTransition("cannot settle while a milestone is running")
    if any(
        m.status == MilestoneStatus.PENDING and _dependencies_passed(run, m) for m in milestones
    ):
        raise IllegalTransition("cannot settle while a milestone is ready")

    updated = run.model_copy(deep=True)
    if any(m.status == MilestoneStatus.AWAITING_APPROVAL for m in milestones):
        updated.status = RunStatus.PAUSED
        return updated
    if any(m.status == MilestoneStatus.AWAITING_INPUT for m in milestones):
        updated.status = RunStatus.AWAITING_INPUT
        return updated

    failed = [
        f"{mid}: {m.feedback}"
        for mid, m in run.milestones.items()
        if m.status == MilestoneStatus.FAILED
    ]
    if failed:
        reason = "; ".join(failed)
        if run.replans < max_replans:
            updated.status = RunStatus.PLANNING
            updated.replans += 1
            updated.replan_reason = reason
        else:
            updated.status = RunStatus.FAILED
            updated.failure = reason
    elif run.milestones and all(m.status == MilestoneStatus.PASSED for m in milestones):
        updated.status = RunStatus.SYNTHESIZING
    else:
        raise IllegalTransition("milestone deadlock while settling an executing run")

    return updated


def ask(run: RunState, question: str) -> RunState:
    """Put a question about the whole run to the user. Planning goes on when it is answered."""
    _require_run_status(run, RunStatus.PLANNING)
    updated = run.model_copy(deep=True)
    updated.status = RunStatus.AWAITING_INPUT
    updated.question = question
    updated.questions_asked += 1
    return updated


def open_questions(run: RunState) -> dict[str, str]:
    """Return every open question by ID. The run's own question is called ``run``."""
    if run.status != RunStatus.AWAITING_INPUT:
        return {}
    if run.question:
        return {"run": run.question}
    return {
        mid: m.question
        for mid, m in run.milestones.items()
        if m.status == MilestoneStatus.AWAITING_INPUT
    }


def add_answer(run: RunState, question_id: str, text: str) -> RunState:
    questions = open_questions(run)
    if question_id not in questions:
        raise IllegalTransition(f"no open question with ID {question_id!r}")
    updated = run.model_copy(deep=True)
    if question_id == "run":
        updated.clarifications.append(
            Clarification(question=run.question, answer=text, source=question_id)
        )
        updated.question = ""
        updated.status = RunStatus.PLANNING
        return updated
    milestone = updated.milestones[question_id]
    milestone.answers.append(f"You asked: {milestone.question}\nThe user answered: {text}")
    milestone.question = ""
    milestone.status = MilestoneStatus.PENDING
    if len(questions) == 1:
        updated.status = RunStatus.EXECUTING
    return updated


def hold_plan(run: RunState, pending: PendingAction) -> RunState:
    """Keep an accepted plan from starting until a person has approved it."""
    _require_run_status(run, RunStatus.EXECUTING)
    updated = run.model_copy(deep=True)
    updated.status = RunStatus.AWAITING_PLAN_APPROVAL
    updated.pending_plan = pending.model_copy(deep=True)
    return updated


def decide_plan(run: RunState, record: ApprovalRecord, *, final: bool) -> RunState:
    """Record a decision about the plan. It starts when the last required approval is in."""
    _require_run_status(run, RunStatus.AWAITING_PLAN_APPROVAL)
    updated = run.model_copy(deep=True)
    pending = updated.pending_plan
    if pending is None or pending.action_id != record.action_id:
        raise IllegalTransition(f"no pending plan with ID {record.action_id!r}")
    if record.decision == "approved" and not final:
        pending.approvals.append(record.model_copy(deep=True))
        return updated
    updated.approvals.extend([*pending.approvals, record.model_copy(deep=True)])
    updated.pending_plan = None
    if record.decision == "approved":
        updated.status = RunStatus.EXECUTING
        return updated
    return fail(updated, "the plan was denied")


def _awaiting(run: RunState, action_id: str) -> str:
    _require_run_status(run, RunStatus.PAUSED)
    for mid, milestone in run.milestones.items():
        if (
            milestone.status == MilestoneStatus.AWAITING_APPROVAL
            and milestone.pending is not None
            and milestone.pending.action_id == action_id
        ):
            return mid
    raise IllegalTransition(f"no pending action with ID {action_id!r}")


def add_approval(run: RunState, record: ApprovalRecord) -> RunState:
    """Record one of several required approvals. The action stays pending."""
    milestone_id = _awaiting(run, record.action_id)
    updated = run.model_copy(deep=True)
    pending = updated.milestones[milestone_id].pending
    if pending is None:
        raise IllegalTransition(f"no pending action with ID {record.action_id!r}")
    pending.approvals.append(record.model_copy(deep=True))
    return updated


def attach_result(
    run: RunState, action_id: str, *, artifacts: list[ArtifactRef], tainted: bool
) -> RunState:
    """Give the next attempt the stored output of an approved action, and its taint."""
    updated = run.model_copy(deep=True)
    milestone = updated.milestones[_awaiting(run, action_id)]
    milestone.carried_artifacts.extend(artifacts)
    milestone.tainted |= tainted
    return updated


def claim(run: RunState, record: ApprovalRecord) -> RunState:
    """Record that an approved call is about to start. Committed before the call is made."""
    _awaiting(run, record.action_id)
    updated = run.model_copy(deep=True)
    updated.executing = record.model_copy(deep=True)
    return updated


def decide(run: RunState, record: ApprovalRecord, note: str) -> RunState:
    milestone_id = _awaiting(run, record.action_id)
    updated = run.model_copy(deep=True)
    milestone = updated.milestones[milestone_id]
    if milestone.pending is not None:
        updated.approvals.extend(milestone.pending.approvals)
    milestone.pending = None
    if updated.executing is not None and updated.executing.action_id == record.action_id:
        updated.executing = None
    milestone.carryover.append(note)
    milestone.status = MilestoneStatus.PENDING
    updated.approvals.append(record.model_copy(deep=True))
    if all(m.pending is None for m in updated.milestones.values()):
        updated.status = RunStatus.EXECUTING
    return updated


def recover(run: RunState, *, max_attempts: int) -> RunState:
    updated = run.model_copy(deep=True)
    for milestone in updated.milestones.values():
        if milestone.status == MilestoneStatus.RUNNING:
            milestone.status = (
                MilestoneStatus.PENDING
                if milestone.attempts < max_attempts
                else MilestoneStatus.FAILED
            )
    return updated


def fail(run: RunState, reason: str) -> RunState:
    updated = run.model_copy(deep=True)
    updated.status = RunStatus.FAILED
    updated.failure = reason
    updated.question, updated.pending_plan = "", None
    if updated.executing is not None:
        # The call started and nobody saw it end.
        updated.executing.result = "unknown"
        updated.approvals.append(updated.executing)
        updated.executing = None
    return updated
