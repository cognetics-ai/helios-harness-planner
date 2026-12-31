import json

import pytest
from pydantic import BaseModel, ValidationError

from helios.contracts import (
    ApprovalRecord,
    Criterion,
    HistoryEntry,
    MilestoneSpec,
    MilestoneState,
    MilestoneStatus,
    OutcomeStatus,
    PendingAction,
    PlanDraft,
    RunState,
    RunStatus,
    VerifierReport,
    WorkerOutcome,
)


@pytest.fixture
def milestone_spec() -> MilestoneSpec:
    return MilestoneSpec(
        id="m1",
        title="Prepare report",
        objective="Save the results as JSON",
        depends_on=[],
        allowed_tools=["write_report"],
        expected_artifacts=["report.json"],
        acceptance_criteria=[
            Criterion(
                id="c1",
                kind="artifact_exists",
                description="The report exists",
                artifact="report.json",
                expected=None,
            )
        ],
    )


@pytest.mark.parametrize("model", [PlanDraft, VerifierReport])
def test_wire_schemas_have_no_defaults_or_constraints(model: type[BaseModel]) -> None:
    forbidden = {
        "default",
        "minLength",
        "maxLength",
        "pattern",
        "minItems",
        "maxItems",
        "minimum",
        "maximum",
    }

    def check_schema(node: object) -> None:
        if isinstance(node, dict):
            assert forbidden.isdisjoint(node)
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for child in node.values():
                check_schema(child)
        elif isinstance(node, list):
            for child in node:
                check_schema(child)

    check_schema(model.model_json_schema())


@pytest.mark.parametrize(
    ("model", "data"),
    [
        (PlanDraft, {"direct_answer": None, "assumptions": [], "milestones": []}),
        (HistoryEntry, {"goal": "Summarize the results", "answer": "The report is ready"}),
    ],
)
def test_extra_fields_are_rejected(model: type[BaseModel], data: dict[str, object]) -> None:
    with pytest.raises(ValidationError) as exc_info:
        model.model_validate({**data, "unexpected": True})

    error = exc_info.value.errors()[0]
    assert error["loc"] == ("unexpected",)
    assert error["type"] == "extra_forbidden"


def test_run_state_round_trips_through_json(milestone_spec: MilestoneSpec) -> None:
    pending = PendingAction(
        action_id="write-1",
        milestone_id="m1",
        tool="write_report",
        args={"name": "report.json", "rows": [{"count": 3}]},
        reason="Approve writing the report",
    )
    state = RunState(
        run_id="run-1",
        goal="Prepare the report",
        status=RunStatus.PAUSED,
        milestones={
            "m1": MilestoneState(
                spec=milestone_spec,
                status=MilestoneStatus.AWAITING_APPROVAL,
                attempts=1,
                carryover=["The report has three rows"],
                pending=pending,
            )
        },
        retired_ids=["m2"],
        replans=1,
        tokens=120,
        active_seconds=1.25,
        approvals=[
            ApprovalRecord(
                action_id="read-1",
                tool="read_results",
                args_sha256="a" * 64,
                decision="approved",
                actor="user",
            )
        ],
    )

    encoded = json.dumps(state.model_dump(mode="json"))
    decoded = json.loads(encoded)

    assert decoded["status"] == "paused"
    assert decoded["milestones"]["m1"]["status"] == "awaiting_approval"
    assert RunState.model_validate(decoded) == state


def test_mutable_defaults_are_not_shared(milestone_spec: MilestoneSpec) -> None:
    first_run = RunState(run_id="first", goal="Prepare the report")
    second_run = RunState(run_id="second", goal="Prepare the report")
    assert first_run.milestones is not second_run.milestones
    assert first_run.retired_ids is not second_run.retired_ids
    assert first_run.approvals is not second_run.approvals

    first_milestone = MilestoneState(spec=milestone_spec)
    second_milestone = MilestoneState(spec=milestone_spec)
    assert first_milestone.carryover is not second_milestone.carryover

    first_outcome = WorkerOutcome(status=OutcomeStatus.FINISHED)
    second_outcome = WorkerOutcome(status=OutcomeStatus.FINISHED)
    assert first_outcome.artifacts is not second_outcome.artifacts
    assert first_outcome.ledger is not second_outcome.ledger
