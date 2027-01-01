"""Validate plan drafts and query milestone dependencies."""

import json
import re
from collections.abc import Collection, Container, Iterable, Mapping
from graphlib import CycleError, TopologicalSorter
from typing import NoReturn

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for

from helios.contracts import MilestoneSpec, MilestoneState, MilestoneStatus, PlanDraft

_MILESTONE_ID = re.compile(r"m[1-9][0-9]{0,3}")
_ARTIFACT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}(\.[A-Za-z0-9]{1,8})?")


class PlanInvalid(ValueError):
    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("\n".join(errors))


def _reject_non_json_constant(value: str) -> NoReturn:
    raise ValueError(f"{value} is not a JSON value")


def _check_json_schema(expected: str) -> None:
    schema = json.loads(expected, parse_constant=_reject_non_json_constant)
    if isinstance(schema, bool):
        return
    if not isinstance(schema, dict):
        raise ValueError("a JSON Schema must be an object or a boolean")
    if not isinstance(schema.get("$schema", ""), str):
        raise ValueError("$schema must be a string")

    validator_for(schema, default=Draft202012Validator).check_schema(schema)


def _check_criteria(milestone: MilestoneSpec, errors: list[str]) -> None:
    if not milestone.acceptance_criteria:
        errors.append(f"milestone {milestone.id!r} must have at least one acceptance criterion")

    artifacts = set(milestone.expected_artifacts)
    seen: set[str] = set()
    for criterion in milestone.acceptance_criteria:
        label = f"milestone {milestone.id!r}, criterion {criterion.id!r}"
        if criterion.id in seen:
            errors.append(f"milestone {milestone.id!r} has duplicate criterion ID {criterion.id!r}")
        seen.add(criterion.id)

        if criterion.kind != "semantic" and criterion.artifact not in artifacts:
            errors.append(f"{label} must name an expected artifact, got {criterion.artifact!r}")

        if criterion.kind not in ("artifact_contains", "artifact_json_schema"):
            continue
        if criterion.expected is None:
            errors.append(f"{label} requires expected for {criterion.kind}")
        elif criterion.kind == "artifact_json_schema":
            try:
                _check_json_schema(criterion.expected)
            except SchemaError as exc:
                errors.append(f"{label} has invalid JSON Schema: {exc.message}")
            except (ValueError, RecursionError) as exc:
                errors.append(f"{label} has invalid JSON Schema: {exc}")


def validate_plan(
    draft: PlanDraft,
    *,
    tools: Container[str],
    max_milestones: int,
    passed: Iterable[str] = (),
    retired: Iterable[str] = (),
    may_ask: bool = False,
    profiles: Container[str] = (),
    skills: Mapping[str, Collection[str]] | None = None,
) -> None:
    """Raise ``PlanInvalid`` with every problem. ``skills`` maps a skill to its tools."""
    skills = skills or {}
    errors: list[str] = []
    passed_ids = set(passed)
    retired_ids = set(retired)

    if draft.clarifying_question is not None:
        if not draft.clarifying_question.strip():
            errors.append("clarifying_question must be null or a question")
        if draft.milestones or draft.direct_answer is not None:
            errors.append("clarifying_question cannot accompany milestones or direct_answer")
        if not may_ask:
            errors.append("no more questions may be asked; plan with a stated assumption")
    elif draft.direct_answer is not None:
        if not draft.direct_answer.strip():
            errors.append("direct_answer must be non-empty")
        if draft.milestones:
            errors.append("direct_answer cannot accompany milestones")
        if passed_ids or retired_ids:
            errors.append("direct_answer is allowed only on the first plan")
    elif not draft.milestones:
        errors.append("a plan without direct_answer must have at least one milestone")

    count = len(draft.milestones) + len(passed_ids)
    if count > max_milestones:
        errors.append(f"{count} new and passed milestones exceed max_milestones ({max_milestones})")

    known_ids = passed_ids | {milestone.id for milestone in draft.milestones}
    seen: set[str] = set()
    for milestone in draft.milestones:
        mid = milestone.id
        if not _MILESTONE_ID.fullmatch(mid):
            errors.append(f"invalid milestone ID {mid!r}")
        if mid in seen:
            errors.append(f"duplicate milestone ID {mid!r}")
        seen.add(mid)
        if mid in passed_ids:
            errors.append(f"milestone ID {mid!r} is already passed")
        if mid in retired_ids:
            errors.append(f"milestone ID {mid!r} is retired")

        for dependency in milestone.depends_on:
            if dependency == mid:
                errors.append(f"milestone {mid!r} cannot depend on itself")
            elif dependency not in known_ids:
                errors.append(f"milestone {mid!r} has unknown dependency {dependency!r}")
        for tool in milestone.allowed_tools:
            if tool not in tools:
                errors.append(f"milestone {mid!r} has unknown tool {tool!r}")
        if milestone.profile is not None and milestone.profile not in profiles:
            errors.append(f"milestone {mid!r} has unknown profile {milestone.profile!r}")
        for skill in milestone.skills:
            if skill not in skills:
                errors.append(f"milestone {mid!r} has unknown skill {skill!r}")
                continue
            missing = [tool for tool in skills[skill] if tool not in milestone.allowed_tools]
            if missing:
                errors.append(
                    f"milestone {mid!r} uses skill {skill!r}, so allowed_tools must include "
                    f"{', '.join(missing)}"
                )
        for artifact in milestone.expected_artifacts:
            if not _ARTIFACT_NAME.fullmatch(artifact):
                errors.append(f"milestone {mid!r} has invalid artifact name {artifact!r}")
        _check_criteria(milestone, errors)

    if errors:
        raise PlanInvalid(errors)

    graph = {milestone.id: milestone.depends_on for milestone in draft.milestones}
    try:
        TopologicalSorter(graph).prepare()
    except CycleError as exc:
        cycle = " -> ".join(exc.args[1])
        raise PlanInvalid([f"dependency cycle detected: {cycle}"]) from exc


def ready(milestones: Mapping[str, MilestoneState]) -> list[str]:
    passed = {mid for mid, state in milestones.items() if state.status == MilestoneStatus.PASSED}
    return [
        mid
        for mid, state in milestones.items()
        if state.status == MilestoneStatus.PENDING and passed.issuperset(state.spec.depends_on)
    ]


def ancestors(milestones: Mapping[str, MilestoneState], milestone_id: str) -> list[str]:
    found: set[str] = set()
    dependencies = list(milestones[milestone_id].spec.depends_on)
    while dependencies:
        mid = dependencies.pop()
        if mid in milestones and mid not in found:
            found.add(mid)
            dependencies.extend(milestones[mid].spec.depends_on)
    return [mid for mid in milestones if mid in found]
