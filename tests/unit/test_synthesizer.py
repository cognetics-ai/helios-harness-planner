import json
import os
from unittest.mock import AsyncMock, Mock, call

import pytest
from google.adk.artifacts import InMemoryArtifactService
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from helios.artifacts import ArtifactStore
from helios.config import HarnessConfig
from helios.contracts import (
    ArtifactRef,
    MemoryEntry,
    MilestoneSpec,
    MilestoneState,
    MilestoneStatus,
    RunState,
    RunStatus,
)
from helios.structured import RoleFailed
from helios.synthesizer import synthesize
from tests.support.scripted_llm import ScriptedLlm, Turn, text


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


def _milestone(
    mid: str, *dependencies: str, status: MilestoneStatus = MilestoneStatus.PASSED
) -> MilestoneState:
    return MilestoneState(
        spec=MilestoneSpec(
            id=mid,
            title=f"Milestone {mid}",
            objective="Prepare the supporting evidence",
            depends_on=list(dependencies),
            allowed_tools=[],
            expected_artifacts=[],
            acceptance_criteria=[],
        ),
        status=status,
    )


def _run(*milestones: MilestoneState) -> RunState:
    return RunState(
        run_id="r1",
        goal="Report how many sources were reviewed",
        status=RunStatus.SYNTHESIZING,
        milestones={milestone.spec.id: milestone for milestone in milestones},
    )


def _memory(mid: str, summary: str, *artifacts: ArtifactRef) -> MemoryEntry:
    return MemoryEntry(
        milestone_id=mid,
        title=f"Milestone {mid}",
        summary=summary,
        artifacts=list(artifacts),
        tainted=False,
    )


def _prompt(model: ScriptedLlm) -> str:
    content = model.requests[0].contents
    assert len(content) == 1 and content[0].role == "user"
    return "".join(part.text for part in content[0].parts or () if part.text is not None)


def _section(prompt: str, tag: str) -> str:
    return prompt.split(f"<{tag}>\n", 1)[1].split(f"\n</{tag}>", 1)[0]


async def test_answer_uses_goal_and_memory(store: ArtifactStore) -> None:
    run = _run(
        _milestone("m1"), _milestone("m2", "m1"), _milestone("m3", status=MilestoneStatus.FAILED)
    )
    run.retired_ids = ["m4"]
    run.replan_reason = "private failure reason"
    memory = {
        "m1": _memory("m1", "Two sources were reviewed"),
        "m2": _memory("m2", "One source had a date"),
        "m3": _memory("m3", "unverified failed result"),
        "m4": _memory("m4", "unverified retired result"),
    }
    model = ScriptedLlm(text("Two sources were reviewed, one dated."))
    router = Mock(return_value=model)

    answer, tokens = await synthesize(
        run, memory, store=store, router=router, config=HarnessConfig()
    )

    assert answer == "Two sources were reviewed, one dated."
    assert tokens == 15
    assert len(model.requests) == 1
    router.assert_called_once_with("synthesizer", 1)
    prompt = _prompt(model)
    assert _section(prompt, "goal") == run.goal
    assert json.loads(_section(prompt, "memory")) == [
        {"milestone_id": "m1", "title": "Milestone m1", "summary": "Two sources were reviewed"},
        {"milestone_id": "m2", "title": "Milestone m2", "summary": "One source had a date"},
    ]
    assert "unverified" not in prompt
    assert "private failure reason" not in prompt


async def test_final_artifacts_are_included_and_cut(
    store: ArtifactStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run(_milestone("m1"), _milestone("m2", "m1"), _milestone("m3"))
    source = await store.put("m1.a1", "intermediate.txt", "Intermediate artifact content")
    large_content = "é" * 200 + "omitted-tail"
    final = await store.put("m2.a1", "report.txt", large_content)
    independent = await store.put("m3.a2", "report.txt", "Independent result")
    memory = {
        "m1": _memory("m1", "Found source", source),
        "m2": _memory("m2", "Wrote the report", final),
        "m3": _memory("m3", "Independent check", independent),
    }
    load = AsyncMock(wraps=store.get)
    monkeypatch.setattr(store, "get", load)
    model = ScriptedLlm(text("The report and independent check agree."))

    await synthesize(
        run,
        memory,
        store=store,
        router=Mock(return_value=model),
        config=HarnessConfig(max_observation_chars=200),
    )

    assert load.await_args_list == [call(final), call(independent)]
    prompt = _prompt(model)
    assert "Found source" in prompt
    assert "Intermediate artifact content" not in prompt
    assert "omitted-tail" not in prompt
    assert json.loads(_section(prompt, "artifacts")) == [
        {"milestone_id": "m2", "name": "report.txt", "content": large_content[:200], "cut": True},
        {"milestone_id": "m3", "name": "report.txt", "content": "Independent result", "cut": False},
    ]


@pytest.mark.parametrize(
    ("reply", "reason", "tokens"),
    [
        pytest.param(text(" \n\t"), "empty reply", 15, id="blank"),
        pytest.param(
            LlmResponse(
                error_code="provider_error",
                error_message="provider stopped",
                usage_metadata=types.GenerateContentResponseUsageMetadata(total_token_count=9),
            ),
            "provider stopped",
            9,
            id="failed-event",
        ),
        pytest.param(RuntimeError("model unavailable"), "model unavailable", 0, id="exception"),
    ],
)
async def test_empty_or_failed_reply_raises(
    store: ArtifactStore, reply: Turn, reason: str, tokens: int
) -> None:
    model = ScriptedLlm(reply)

    with pytest.raises(RoleFailed, match=reason) as exc_info:
        await synthesize(
            _run(), {}, store=store, router=Mock(return_value=model), config=HarnessConfig()
        )

    assert exc_info.value.tokens == tokens
    assert len(model.requests) == 1


async def test_no_tools(store: ArtifactStore) -> None:
    model = ScriptedLlm(text("Answer in ordinary text."))

    answer, _ = await synthesize(
        _run(), {}, store=store, router=Mock(return_value=model), config=HarnessConfig()
    )

    request = model.requests[0]
    assert answer == "Answer in ordinary text."
    assert not request.config.tools
    assert not request.tools_dict
    assert request.config.response_schema is None
    assert "using only the verified results given" in str(request.config.system_instruction)
