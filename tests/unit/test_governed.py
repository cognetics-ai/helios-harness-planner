import json
import os
from typing import Any
from unittest.mock import Mock

import pytest
from google.adk.artifacts import InMemoryArtifactService
from google.adk.tools import FunctionTool, ToolContext

from helios.artifacts import ArtifactStore
from helios.config import HarnessConfig
from helios.contracts import OutcomeStatus, PendingAction
from helios.guard import AttemptGuard
from helios.tools.execution import action_id, args_sha256, idempotency_key
from helios.tools.governed import GovernedTool
from helios.tools.registry import Effect, ToolSpec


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


def _tool(
    spec: ToolSpec, guard: AttemptGuard, store: ArtifactStore, config: HarnessConfig
) -> GovernedTool:
    return GovernedTool(
        spec, guard=guard, store=store, config=config, run_id="r1", milestone_id="m1", scope="m1.a1"
    )


async def _invoke(tool: GovernedTool, **args: Any) -> dict[str, Any]:
    return await tool.run_async(args=args, tool_context=Mock(spec=ToolContext))


@pytest.mark.parametrize("untrusted", [False, True])
async def test_happy_path_labels_untrusted_data(store: ArtifactStore, untrusted: bool) -> None:
    config = HarnessConfig()
    guard = AttemptGuard(config)

    async def read_report(query: str) -> dict[str, str]:
        """Read a report by query."""
        assert guard.tainted is untrusted
        return {"value": query, "key": idempotency_key()}

    tool = _tool(
        ToolSpec(read_report, Effect.READ, untrusted_output=untrusted), guard, store, config
    )

    reply = await _invoke(tool, query="draft")

    data = {"value": "draft", "key": action_id("r1", "m1", "read_report", {"query": "draft"})}
    assert reply == {
        "status": "ok",
        "call_id": "call1",
        "untrusted": untrusted,
        "data": f"<untrusted>\n{json.dumps(data)}\n</untrusted>" if untrusted else data,
    }
    assert guard.tainted is untrusted


async def test_irreversible_tool_never_runs_without_approval(store: ArtifactStore) -> None:
    config = HarnessConfig()
    guard = AttemptGuard(config)
    calls: list[str] = []

    async def publish(target: str, metadata: dict[str, list[str]]) -> str:
        """Publish the report to its audience."""
        calls.append(target)
        return "published"

    args = {"target": "report", "metadata": {"readers": ["reviewer"]}}
    tool = _tool(ToolSpec(publish, Effect.IRREVERSIBLE, idempotent=True), guard, store, config)

    reply = await _invoke(tool, **args)

    assert reply == {"status": "approval_required"}
    assert calls == []
    assert guard.outcome is not None
    assert guard.outcome.status == OutcomeStatus.NEEDS_APPROVAL
    pending = guard.outcome.pending
    assert isinstance(pending, PendingAction)
    assert pending.args == args
    assert pending.action_id == action_id("r1", "m1", "publish", args)
    assert pending.milestone_id == "m1"
    assert pending.tool == "publish"
    assert pending.reason
    assert not guard.tainted


async def test_write_needs_approval_only_when_tainted(store: ArtifactStore) -> None:
    config = HarnessConfig()
    guard = AttemptGuard(config)
    writes: list[str] = []

    async def write_report(value: str) -> str:
        """Write a draft to the report."""
        writes.append(value)
        return value

    async def read_report() -> str:
        """Read text from the report."""
        return "external text"

    write = _tool(
        ToolSpec(write_report, Effect.WRITE, idempotent=True, untrusted_output=False),
        guard,
        store,
        config,
    )
    read = _tool(ToolSpec(read_report, Effect.READ), guard, store, config)

    assert await _invoke(write, value="clean") == {
        "status": "ok",
        "call_id": "call1",
        "untrusted": False,
        "data": "clean",
    }
    assert not guard.tainted
    assert (await _invoke(read))["data"] == "<untrusted>\nexternal text\n</untrusted>"
    assert guard.tainted
    assert await _invoke(write, value="tainted") == {"status": "approval_required"}
    assert writes == ["clean"]
    assert guard.outcome is not None
    assert guard.outcome.status == OutcomeStatus.NEEDS_APPROVAL
    assert guard.outcome.pending is not None
    assert guard.outcome.pending.args == {"value": "tainted"}


async def test_large_result_spills_to_an_artifact(store: ArtifactStore) -> None:
    config = HarnessConfig(max_observation_chars=200)
    guard = AttemptGuard(config)
    payload = {"text": "é" * 400, "tail": "only in the artifact"}

    async def read_report() -> dict[str, str]:
        """Read a large report."""
        return payload

    tool = _tool(ToolSpec(read_report, Effect.READ), guard, store, config)

    reply = await _invoke(tool)

    assert reply["status"] == "ok"
    assert reply["untrusted"] is True
    assert reply["truncated"] is True
    assert reply["artifact"] == "call1.txt"
    ref = guard.artifacts["call1.txt"]
    assert ref.key == "r1.m1.a1.obs.call1.txt"
    stored = await store.get(ref)
    assert json.loads(stored) == payload
    preview = reply["data"].removeprefix("<untrusted>\n").removesuffix("\n</untrusted>")
    assert stored.startswith(preview)
    assert 0 < len(preview) <= config.max_observation_chars
    assert "only in the artifact" not in preview


async def test_denied_calls_do_not_run(store: ArtifactStore) -> None:
    config = HarnessConfig(max_tool_calls=1)
    guard = AttemptGuard(config)
    calls: list[str] = []

    async def read_report(query: str) -> str:
        """Read a report by query."""
        calls.append(query)
        return query

    tool = _tool(ToolSpec(read_report, Effect.READ), guard, store, config)

    assert (await _invoke(tool, query="first"))["status"] == "ok"
    denied = await _invoke(tool, query="second")

    assert denied["status"] == "denied"
    assert "budget" in denied["error"]
    assert calls == ["first"]


async def test_ledger_records_every_call_without_content(store: ArtifactStore) -> None:
    config = HarnessConfig()
    guard = AttemptGuard(config)

    async def read_report(query: str) -> str:
        """Read a report by query."""
        if query == "error argument":
            raise RuntimeError("private failure detail")
        return "private result text"

    async def write_report(value: str) -> str:
        """Write a report."""
        pytest.fail("the tainted write must wait for approval")

    read = _tool(ToolSpec(read_report, Effect.READ), guard, store, config)
    write = _tool(ToolSpec(write_report, Effect.WRITE, idempotent=True), guard, store, config)

    assert (await _invoke(read, query="first argument"))["status"] == "ok"
    assert (await _invoke(read, query="error argument"))["status"] == "error"
    assert (await _invoke(write, value="pending content"))["status"] == "approval_required"
    assert (await _invoke(read, query="denied argument"))["status"] == "denied"

    assert [record.status for record in guard.ledger] == [
        "ok",
        "error",
        "approval_required",
        "denied",
    ]
    assert [record.args_sha256 for record in guard.ledger] == [
        args_sha256({"query": "first argument"}),
        args_sha256({"query": "error argument"}),
        args_sha256({"value": "pending content"}),
        args_sha256({"query": "denied argument"}),
    ]
    for record in guard.ledger:
        assert record.duration_ms >= 0
        assert set(record.model_dump()) == {
            "tool",
            "args_sha256",
            "status",
            "duration_ms",
            "call_id",
            "args_summary",
        }


def test_declaration_matches_the_function(store: ArtifactStore) -> None:
    config = HarnessConfig()

    async def read_report(query: str, limit: int = 3) -> list[str]:
        """Read a bounded number of matching reports."""
        return [query] * limit

    tool = _tool(ToolSpec(read_report, Effect.READ), AttemptGuard(config), store, config)

    declaration = tool._get_declaration()

    assert tool.name == "read_report"
    assert declaration is not None
    assert declaration == FunctionTool(read_report)._get_declaration()


async def test_calls_can_be_cited_without_leaking(store: ArtifactStore) -> None:
    async def read_report(query: str) -> str:
        """Read a report."""
        return query

    config = HarnessConfig()
    guard = AttemptGuard(config)
    read = _tool(ToolSpec(read_report, Effect.READ), guard, store, config)
    first = await _invoke(read, query="password=hunter2secret")
    second = await _invoke(read, query="x" * 1000)
    assert [first["call_id"], second["call_id"]] == ["call1", "call2"]
    assert [record.call_id for record in guard.ledger] == ["call1", "call2"]
    assert "hunter2secret" not in guard.ledger[0].args_summary
    assert "query" in guard.ledger[0].args_summary
    assert len(guard.ledger[1].args_summary) < 320
