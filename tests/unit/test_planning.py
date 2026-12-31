from typing import Literal

import pytest

from helios.contracts import Criterion, MilestoneSpec, MilestoneState, MilestoneStatus, PlanDraft
from helios.planning import PlanInvalid, ancestors, ready, validate_plan


def _milestone(
    milestone_id: str,
    *,
    depends_on: list[str] | None = None,
    allowed_tools: list[str] | None = None,
    expected_artifacts: list[str] | None = None,
    acceptance_criteria: list[Criterion] | None = None,
) -> MilestoneSpec:
    return MilestoneSpec(
        id=milestone_id,
        title=f"Milestone {milestone_id}",
        objective="Complete the milestone",
        depends_on=depends_on or [],
        allowed_tools=allowed_tools or [],
        expected_artifacts=expected_artifacts or [],
        acceptance_criteria=[_criterion()] if acceptance_criteria is None else acceptance_criteria,
    )


def _criterion() -> Criterion:
    return Criterion(
        id="c1", kind="semantic", description="Objective met", artifact=None, expected=None
    )


def _artifact_milestone(
    kind: Literal["artifact_exists", "artifact_contains", "artifact_json_schema"],
    *,
    artifact: str | None = "report.json",
    expected: str | None = None,
) -> MilestoneSpec:
    return _milestone(
        "m1",
        expected_artifacts=["report.json"],
        acceptance_criteria=[
            Criterion(
                id="c1", kind=kind, description="Check report", artifact=artifact, expected=expected
            )
        ],
    )


def _plan(*milestones: MilestoneSpec, direct_answer: str | None = None) -> PlanDraft:
    return PlanDraft(direct_answer=direct_answer, assumptions=[], milestones=list(milestones))


def test_valid_plan_passes() -> None:
    draft = _plan(
        _milestone("m4", depends_on=["m2", "m3"]),
        _milestone("m2", depends_on=["m1"], allowed_tools=["read"]),
        _milestone("m3", depends_on=["m1"]),
        _milestone("m1"),
    )

    assert validate_plan(draft, tools={"read"}, max_milestones=4) is None
    assert validate_plan(_plan(direct_answer="Done"), tools=set(), max_milestones=4) is None
    assert (
        validate_plan(
            _plan(_artifact_milestone("artifact_json_schema", expected='{"type": "object"}')),
            tools=set(),
            max_milestones=4,
        )
        is None
    )


@pytest.mark.parametrize(
    ("draft", "message"),
    [
        pytest.param(_plan(direct_answer=""), "direct_answer must be non-empty", id="empty-answer"),
        pytest.param(
            _plan(_milestone("m1"), direct_answer="Done"),
            "direct_answer cannot accompany milestones",
            id="answer-with-milestones",
        ),
        pytest.param(_plan(), "at least one milestone", id="missing-milestones"),
        pytest.param(
            _plan(_milestone("m1"), _milestone("m2"), _milestone("m3")),
            "max_milestones (2)",
            id="too-many-milestones",
        ),
        pytest.param(_plan(_milestone("m01")), "invalid milestone ID 'm01'", id="invalid-id"),
        pytest.param(
            _plan(_milestone("m1"), _milestone("m1")),
            "duplicate milestone ID 'm1'",
            id="duplicate-id",
        ),
        pytest.param(
            _plan(_milestone("m1", depends_on=["m2"])),
            "unknown dependency 'm2'",
            id="unknown-dependency",
        ),
        pytest.param(
            _plan(_milestone("m1", depends_on=["m1"])),
            "cannot depend on itself",
            id="self-dependency",
        ),
        pytest.param(
            _plan(_milestone("m1", allowed_tools=["delete"])),
            "unknown tool 'delete'",
            id="unknown-tool",
        ),
        pytest.param(
            _plan(_milestone("m1", expected_artifacts=["../report.json"])),
            "invalid artifact name '../report.json'",
            id="invalid-artifact",
        ),
        pytest.param(
            _plan(_milestone("m1", acceptance_criteria=[])),
            "at least one acceptance criterion",
            id="missing-criterion",
        ),
        pytest.param(
            _plan(_milestone("m1", acceptance_criteria=[_criterion(), _criterion()])),
            "duplicate criterion ID 'c1'",
            id="duplicate-criterion",
        ),
        pytest.param(
            _plan(_artifact_milestone("artifact_exists", artifact="other.json")),
            "must name an expected artifact",
            id="undeclared-criterion-artifact",
        ),
        pytest.param(
            _plan(_artifact_milestone("artifact_exists", artifact=None)),
            "must name an expected artifact",
            id="missing-criterion-artifact",
        ),
        pytest.param(
            _plan(_artifact_milestone("artifact_contains")), "requires expected", id="missing-text"
        ),
        pytest.param(
            _plan(_artifact_milestone("artifact_json_schema")),
            "requires expected",
            id="missing-schema",
        ),
        pytest.param(
            _plan(_artifact_milestone("artifact_json_schema", expected="{")),
            "invalid JSON Schema",
            id="malformed-schema-json",
        ),
        pytest.param(
            _plan(_artifact_milestone("artifact_json_schema", expected='{"type": "bogus"}')),
            "invalid JSON Schema",
            id="invalid-schema",
        ),
        pytest.param(
            _plan(_artifact_milestone("artifact_json_schema", expected='{"$schema": []}')),
            "invalid JSON Schema",
            id="invalid-schema-dialect",
        ),
        pytest.param(
            _plan(_artifact_milestone("artifact_json_schema", expected='{"const": NaN}')),
            "invalid JSON Schema",
            id="non-json-schema-value",
        ),
    ],
)
def test_each_rule_is_enforced(draft: PlanDraft, message: str) -> None:
    with pytest.raises(PlanInvalid) as exc_info:
        validate_plan(draft, tools={"read"}, max_milestones=2)

    assert len(exc_info.value.errors) == 1
    assert message in exc_info.value.errors[0]
    assert message in str(exc_info.value)


def test_all_errors_are_reported_together() -> None:
    draft = _plan(
        _milestone("m1", depends_on=["m2", "m9"], allowed_tools=["missing"]),
        _milestone("m2", depends_on=["m1"], expected_artifacts=["bad name"]),
    )

    with pytest.raises(PlanInvalid) as exc_info:
        validate_plan(draft, tools={"read"}, max_milestones=2)

    errors = exc_info.value.errors
    assert len(errors) == 3
    assert any("unknown dependency 'm9'" in error for error in errors)
    assert any("unknown tool 'missing'" in error for error in errors)
    assert any("invalid artifact name 'bad name'" in error for error in errors)


@pytest.mark.parametrize("count", [2, 3])
def test_cycle_is_detected(count: int) -> None:
    ids = [f"m{i}" for i in range(1, count + 1)]
    draft = _plan(*(_milestone(mid, depends_on=[ids[i - 1]]) for i, mid in enumerate(ids)))

    with pytest.raises(PlanInvalid, match="cycle") as exc_info:
        validate_plan(draft, tools=set(), max_milestones=count)

    assert len(exc_info.value.errors) == 1


def test_replan_may_depend_on_passed_but_not_reuse_ids() -> None:
    draft = _plan(_milestone("m3", depends_on=["m1"]))
    assert (
        validate_plan(draft, tools=set(), max_milestones=2, passed=["m1"], retired=["m2"]) is None
    )

    with pytest.raises(PlanInvalid, match=r"max_milestones \(1\)"):
        validate_plan(draft, tools=set(), max_milestones=1, passed=["m1"], retired=["m2"])

    for reused_id, status in [("m1", "passed"), ("m2", "retired")]:
        with pytest.raises(PlanInvalid, match=rf"'{reused_id}'.*{status}"):
            validate_plan(
                _plan(_milestone(reused_id)),
                tools=set(),
                max_milestones=2,
                passed=["m1"],
                retired=["m2"],
            )

    with pytest.raises(PlanInvalid, match="unknown dependency 'm2'"):
        validate_plan(
            _plan(_milestone("m3", depends_on=["m2"])),
            tools=set(),
            max_milestones=2,
            passed=["m1"],
            retired=["m2"],
        )

    with pytest.raises(PlanInvalid, match="direct_answer is allowed only on the first plan"):
        validate_plan(_plan(direct_answer="Done"), tools=set(), max_milestones=2, retired=["m2"])


def test_ready_respects_dependencies_and_order() -> None:
    milestones = {
        "m7": MilestoneState(spec=_milestone("m7"), status=MilestoneStatus.PASSED),
        "m4": MilestoneState(spec=_milestone("m4", depends_on=["m7"])),
        "m2": MilestoneState(spec=_milestone("m2", depends_on=["m7"])),
        "m3": MilestoneState(spec=_milestone("m3", depends_on=["m2", "m7"])),
        "m1": MilestoneState(spec=_milestone("m1")),
        "m6": MilestoneState(spec=_milestone("m6"), status=MilestoneStatus.RUNNING),
        "m5": MilestoneState(spec=_milestone("m5"), status=MilestoneStatus.FAILED),
        "m8": MilestoneState(spec=_milestone("m8"), status=MilestoneStatus.AWAITING_APPROVAL),
    }

    assert ready(milestones) == ["m4", "m2", "m1"]


def test_ancestors_are_transitive() -> None:
    specs = [
        _milestone("m3", depends_on=["m1"]),
        _milestone("m5", depends_on=["m2"]),
        _milestone("m1"),
        _milestone("m2", depends_on=["m1"]),
        _milestone("m4", depends_on=["m2", "m3"]),
    ]
    milestones = {spec.id: MilestoneState(spec=spec) for spec in specs}

    assert ancestors(milestones, "m4") == ["m3", "m1", "m2"]
    assert ancestors(milestones, "m1") == []
