import json
import os
from typing import Literal
from unittest.mock import Mock

import pytest
from google.adk.artifacts import InMemoryArtifactService

from helios.artifacts import ArtifactStore
from helios.config import HarnessConfig
from helios.contracts import (
    ChunkReport,
    Criterion,
    Finding,
    GateDecision,
    Judgement,
    MilestoneSpec,
    OutcomeStatus,
    ToolCallRecord,
    VerifierReport,
    WorkerOutcome,
)
from helios.gate import evaluate
from helios.structured import RoleFailed
from tests.support.scripted_llm import ScriptedLlm, Turn, text

_SCHEMA = '{"type":"object","required":["count"],"properties":{"count":{"type":"integer"}}}'


@pytest.fixture(autouse=True)
def clear_helios_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ:
        if name.upper().startswith("HELIOS_"):
            monkeypatch.delenv(name)


@pytest.fixture
def store() -> ArtifactStore:
    return ArtifactStore(
        InMemoryArtifactService(),
        app_name="helios",
        user_id="user",
        session_id="parent",
        run_id="r1",
    )


def _spec(*criteria: Criterion) -> MilestoneSpec:
    return MilestoneSpec(
        id="m1",
        title="Report findings",
        objective="Summarize the research findings",
        depends_on=[],
        allowed_tools=[],
        expected_artifacts=["report.txt"],
        acceptance_criteria=list(criteria),
    )


def _semantic(cid: str) -> Criterion:
    return Criterion(
        id=cid,
        kind="semantic",
        description=f"Provide evidence for {cid}",
        artifact=None,
        expected=None,
    )


def _report(*judgements: Judgement, feedback: str = "") -> VerifierReport:
    return VerifierReport(judgements=list(judgements), feedback=feedback)


def _judgement(cid: str, passed: bool = True) -> Judgement:
    return Judgement(criterion_id=cid, passed=passed, evidence=f"evidence for {cid}")


def _prompt(model: ScriptedLlm, index: int = 0) -> str:
    return "\n".join(
        part.text
        for content in model.requests[index].contents
        for part in content.parts or ()
        if part.text is not None
    )


def _section(prompt: str, tag: str) -> str:
    return prompt.split(f"<{tag}>\n", 1)[1].split(f"\n</{tag}>", 1)[0]


@pytest.mark.parametrize(
    ("kind", "content", "expected", "passed", "evidence"),
    [
        pytest.param("artifact_exists", "report", None, True, "non-blank", id="exists"),
        pytest.param("artifact_exists", " \n", None, False, "blank", id="exists-but-blank"),
        pytest.param("artifact_exists", None, None, False, "report.txt", id="missing"),
        pytest.param("artifact_contains", "a.b", ".", True, "substring", id="literal-match"),
        pytest.param("artifact_contains", "ab", ".", False, "substring", id="literal-mismatch"),
        pytest.param(
            "artifact_json_schema", '{"count":3}', _SCHEMA, True, "schema", id="valid-json"
        ),
        pytest.param(
            "artifact_json_schema", '{"count":"3"}', _SCHEMA, False, "integer", id="schema-mismatch"
        ),
        pytest.param(
            "artifact_json_schema",
            '{"count":',
            _SCHEMA,
            False,
            "JSONDecodeError",
            id="invalid-json",
        ),
        pytest.param(
            "artifact_json_schema", "NaN", "true", False, "NaN", id="invalid-json-constant"
        ),
        pytest.param(
            "artifact_json_schema",
            '{"count":3}',
            '{"$ref":"#/$defs/c","$defs":{"c":{"type":"object"}}}',
            True,
            "schema",
            id="local-schema-ref",
        ),
    ],
)
async def test_deterministic_checks(
    store: ArtifactStore,
    kind: Literal["artifact_exists", "artifact_contains", "artifact_json_schema"],
    content: str | None,
    expected: str | None,
    passed: bool,
    evidence: str,
) -> None:
    criterion = Criterion(
        id="c1", kind=kind, description="Check the report", artifact="report.txt", expected=expected
    )
    artifacts = [await store.put("m1.a1", "report.txt", content)] if content is not None else []
    outcome = WorkerOutcome(status=OutcomeStatus.FINISHED, artifacts=artifacts)
    router = Mock(side_effect=AssertionError("deterministic checks must run without a model"))

    decision = await evaluate(
        _spec(criterion), outcome, store=store, router=router, config=HarnessConfig()
    )

    assert decision.passed is passed
    assert decision.tokens == 0
    assert len(decision.judgements) == 1
    assert decision.judgements[0].criterion_id == "c1"
    assert decision.judgements[0].passed is passed
    assert evidence in decision.judgements[0].evidence
    router.assert_not_called()


async def test_deterministic_failure_skips_the_model(store: ArtifactStore) -> None:
    model = ScriptedLlm()
    router = Mock(return_value=model)
    missing = Criterion(
        id="exists",
        kind="artifact_exists",
        description="Report exists",
        artifact="report.txt",
        expected=None,
    )
    contains = Criterion(
        id="contains",
        kind="artifact_contains",
        description="Report cites the source",
        artifact="other.txt",
        expected="source",
    )
    outcome = WorkerOutcome(status=OutcomeStatus.FINISHED, summary="Report complete")

    decision = await evaluate(
        _spec(missing, _semantic("semantic"), contains),
        outcome,
        store=store,
        router=router,
        config=HarnessConfig(),
    )

    assert not decision.passed
    assert decision.tokens == 0
    assert [item.criterion_id for item in decision.judgements if not item.passed] == [
        "exists",
        "contains",
    ]
    assert "exists" in decision.feedback and "contains" in decision.feedback
    assert model.requests == []
    router.assert_not_called()


async def test_no_semantic_criteria_means_no_model_call(store: ArtifactStore) -> None:
    ref = await store.put("m1.a1", "report.txt", "final report")
    exists = Criterion(
        id="c1",
        kind="artifact_exists",
        description="Report exists",
        artifact=ref.name,
        expected=None,
    )
    contains = Criterion(
        id="c2",
        kind="artifact_contains",
        description="Report is final",
        artifact=ref.name,
        expected="final",
    )
    outcome = WorkerOutcome(status=OutcomeStatus.FINISHED, artifacts=[ref])
    router = Mock(side_effect=AssertionError("the verifier is not needed"))

    decision = await evaluate(
        _spec(exists, contains), outcome, store=store, router=router, config=HarnessConfig()
    )

    assert decision.passed
    assert decision.tokens == 0
    assert [item.criterion_id for item in decision.judgements] == ["c1", "c2"]
    router.assert_not_called()


@pytest.mark.parametrize("passed", [False, True])
async def test_semantic_pass_and_fail(store: ArtifactStore, passed: bool) -> None:
    outcome = WorkerOutcome(status=OutcomeStatus.FINISHED, summary="A summary")
    report = _report(
        _judgement("c1"),
        _judgement("c2", passed),
        _judgement("c3", passed),
        feedback="Revise the report",
    )
    model = ScriptedLlm(text(report.model_dump_json()))
    router = Mock(return_value=model)

    decision = await evaluate(
        _spec(_semantic("c1"), _semantic("c2"), _semantic("c3")),
        outcome,
        store=store,
        router=router,
        config=HarnessConfig(),
    )

    assert decision.passed is passed
    assert decision.judgements == report.judgements
    assert decision.tokens == 15
    router.assert_called_once_with("verifier", 1)
    assert len(model.requests) == 1
    if not passed:
        assert decision.feedback == "c2: evidence for c2\nc3: evidence for c3\nRevise the report"


@pytest.mark.parametrize(
    ("ids", "error"),
    [
        (("c1",), "missing judgement IDs: c2"),
        (("c1", "c2", "extra"), "unexpected judgement IDs: extra"),
        (("c1", "c2", "c2"), "duplicate judgement IDs: c2"),
    ],
    ids=["missing", "extra", "duplicate"],
)
async def test_verifier_must_judge_exactly_the_requested_ids(
    store: ArtifactStore, ids: tuple[str, ...], error: str
) -> None:
    invalid = _report(*(_judgement(cid) for cid in ids))
    corrected = _report(_judgement("c1"), _judgement("c2"))
    model = ScriptedLlm(text(invalid.model_dump_json()), text(corrected.model_dump_json()))

    decision = await evaluate(
        _spec(_semantic("c1"), _semantic("c2")),
        WorkerOutcome(status=OutcomeStatus.FINISHED),
        store=store,
        router=Mock(return_value=model),
        config=HarnessConfig(max_repairs=1),
    )

    assert decision.passed and decision.judgements == corrected.judgements
    assert decision.tokens == 30
    assert len(model.requests) == 2
    assert error in _prompt(model, 1)


async def test_verifier_sees_ledger_but_not_observations(store: ArtifactStore) -> None:
    content = "é" * 201 + "hidden-artifact-tail"
    large = await store.put("m1.a1", "report.txt", content)
    small = await store.put("m1.a1", "note.txt", "A note")
    ledger = [ToolCallRecord(tool="inspect", args_sha256="a" * 64, status="ok", duration_ms=7)]
    outcome = WorkerOutcome(
        status=OutcomeStatus.FINISHED,
        summary="Verified findings",
        detail="raw-observation and worker-reasoning markers",
        artifacts=[large, small],
        ledger=ledger,
    )
    exists = Criterion(
        id="exists",
        kind="artifact_exists",
        description="Report exists",
        artifact=large.name,
        expected=None,
    )
    semantic = _semantic("c1")
    spec = _spec(exists, semantic)
    model = ScriptedLlm(text(_report(_judgement("c1")).model_dump_json()))

    decision = await evaluate(
        spec,
        outcome,
        store=store,
        router=Mock(return_value=model),
        config=HarnessConfig(max_observation_chars=200, max_verifier_chunks=1),
    )

    assert decision.passed
    assert [item.criterion_id for item in decision.judgements] == ["exists", "c1"]
    prompt = _prompt(model)
    assert _section(prompt, "objective") == spec.objective
    assert _section(prompt, "summary") == outcome.summary
    assert json.loads(_section(prompt, "criteria")) == [semantic.model_dump(mode="json")]
    assert json.loads(_section(prompt, "ledger")) == [
        entry.model_dump(mode="json") for entry in ledger
    ]
    assert json.loads(_section(prompt, "artifacts")) == [
        {"name": "report.txt", "content": content[:200], "cut": True},
        {"name": "note.txt", "content": "A note", "cut": False},
    ]
    assert "raw-observation" not in prompt
    assert "worker-reasoning" not in prompt
    assert "hidden-artifact-tail" not in prompt
    assert not model.requests[0].config.tools


@pytest.mark.parametrize(
    "provider_fails", [False, True], ids=["repairs-exhausted", "provider-error"]
)
async def test_verifier_failure_raises_role_failed(
    store: ArtifactStore, provider_fails: bool
) -> None:
    if provider_fails:
        model = ScriptedLlm(RuntimeError("verifier unavailable"))
        expected_tokens, expected_calls = 0, 1
    else:
        invalid = _report(_judgement("wrong"))
        model = ScriptedLlm(text(invalid.model_dump_json()), text(invalid.model_dump_json()))
        expected_tokens, expected_calls = 30, 2

    with pytest.raises(RoleFailed) as exc_info:
        await evaluate(
            _spec(_semantic("c1")),
            WorkerOutcome(status=OutcomeStatus.FINISHED),
            store=store,
            router=Mock(return_value=model),
            config=HarnessConfig(max_repairs=1),
        )

    assert exc_info.value.tokens == expected_tokens
    assert len(model.requests) == expected_calls


def _chunks(*findings: tuple[str, str, str]) -> Turn:
    report = ChunkReport(
        findings=[
            Finding.model_validate({"criterion_id": cid, "relation": relation, "quote": quote})
            for cid, relation, quote in findings
        ]
    )
    return text(report.model_dump_json())


async def test_every_part_of_a_large_artifact_is_read(store: ArtifactStore) -> None:
    content = "start " + "x" * 400 + " the total is\n wrong"
    large = await store.put("m1.a1", "report.txt", content)
    small = await store.put("m1.a1", "note.txt", "A note")
    model = ScriptedLlm(
        _chunks(("c1", "supports", "start")),
        _chunks(),
        _chunks(("c1", "contradicts", "total is wrong")),
        text(_report(_judgement("c1", False)).model_dump_json()),
    )
    decision = await evaluate(
        _spec(_semantic("c1")),
        WorkerOutcome(status=OutcomeStatus.FINISHED, artifacts=[large, small]),
        store=store,
        router=Mock(return_value=model),
        config=HarnessConfig(max_observation_chars=200),
    )
    assert not decision.passed and decision.tokens == 60
    parts = [json.loads(_section(_prompt(model, n), "part")) for n in range(3)]
    assert [part["from_char"] for part in parts] == [0, 180, 360]
    assert parts[2]["content"] == content[360:]
    described, note = json.loads(_section(_prompt(model, 3), "artifacts"))
    assert described["unread_chars"] == 0 and described["total_chars"] == len(content)
    assert [(item["from_char"], item["relation"]) for item in described["findings"]] == [
        (0, "supports"),
        (360, "contradicts"),
    ]
    assert note == {"name": "note.txt", "content": "A note", "cut": False}


async def test_parts_are_shared_between_artifacts(store: ArtifactStore) -> None:
    refs = [await store.put("m1.a1", name, name[0] * 1000) for name in ("a.txt", "b.txt")]
    model = ScriptedLlm(*[_chunks()] * 3, text(_report(_judgement("c1")).model_dump_json()))
    await evaluate(
        _spec(_semantic("c1")),
        WorkerOutcome(status=OutcomeStatus.FINISHED, artifacts=refs),
        store=store,
        router=Mock(return_value=model),
        config=HarnessConfig(max_observation_chars=200, max_verifier_chunks=3),
    )
    first, second = json.loads(_section(_prompt(model, 3), "artifacts"))
    assert (first["unread_chars"], second["unread_chars"]) == (620, 800)


@pytest.mark.parametrize(
    "finding", [("c1", "supports", "invented"), ("c9", "supports", "x"), ("c1", "supports", " ")]
)
async def test_findings_must_be_real_quotes(
    store: ArtifactStore, finding: tuple[str, str, str]
) -> None:
    ref = await store.put("m1.a1", "report.txt", "x" * 300)
    model = ScriptedLlm(*[_chunks(finding)] * 2)
    with pytest.raises(RoleFailed) as error:
        await evaluate(
            _spec(_semantic("c1")),
            WorkerOutcome(status=OutcomeStatus.FINISHED, artifacts=[ref]),
            store=store,
            router=Mock(return_value=model),
            config=HarnessConfig(max_observation_chars=200, max_repairs=0),
        )
    assert error.value.tokens == 30, "an unread part fails the gate, and its cost is counted"


async def _vote(store: ArtifactStore, *turns: Turn, votes: int = 3) -> GateDecision:
    model = ScriptedLlm(*turns)
    router = Mock(return_value=model)
    decision = await evaluate(
        _spec(_semantic("c1"), _semantic("c2")),
        WorkerOutcome(status=OutcomeStatus.FINISHED, summary="A summary"),
        store=store,
        router=router,
        config=HarnessConfig(verifier_votes=votes, max_repairs=0),
    )
    assert [item.args for item in router.call_args_list] == [
        ("verifier", vote) for vote in range(1, votes + 1)
    ]
    return decision


async def test_majority_decides_each_criterion(store: ArtifactStore) -> None:
    def ballot(first: bool, second: bool, feedback: str) -> Turn:
        report = _report(_judgement("c1", first), _judgement("c2", second), feedback=feedback)
        return text(report.model_dump_json())

    decision = await _vote(
        store, ballot(True, True, "fine"), ballot(True, False, "c2!"), ballot(False, False, "both")
    )
    assert [item.passed for item in decision.judgements] == [True, False]
    assert not decision.passed and decision.disputed == ["c1", "c2"] and decision.tokens == 45
    assert decision.feedback == "c2: evidence for c2\nc2!"

    agreed = await _vote(store, *[ballot(True, True, "")] * 3)
    assert agreed.passed and not agreed.disputed


async def test_a_missing_vote_never_counts_as_a_pass(store: ArtifactStore) -> None:
    def ballot(passed: bool) -> Turn:
        report = _report(_judgement("c1", passed), _judgement("c2", passed))
        return text(report.model_dump_json())

    down = ConnectionError("down")
    assert (await _vote(store, ballot(True), down, ballot(True))).passed
    assert not (await _vote(store, ballot(True), down, ballot(False))).passed
    with pytest.raises(RoleFailed):
        await _vote(store, ballot(True), down, down)


def test_an_even_number_of_votes_is_refused() -> None:
    with pytest.raises(ValueError, match="must be odd"):
        HarnessConfig(verifier_votes=2)
