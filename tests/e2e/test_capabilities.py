"""Profiles, skills, decisions, retrieval and the parallel policy in complete runs."""

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from google.adk.events import Event

from helios.capabilities.catalog import Capabilities
from helios.capabilities.mcp import McpServer, McpToolPolicy, open_mcp
from helios.capabilities.profiles import AgentProfile
from helios.capabilities.skills import SkillSpec
from helios.capabilities.tools import Effect, ToolRegistry, ToolSpec
from helios.config import HarnessConfig
from helios.contracts import MilestoneSpec
from tests.e2e.test_front_end import _intake, _types
from tests.e2e.test_success import _answer, _finish, _milestone, _pass, _plan, _state
from tests.support.harness import Harness, helios_metadata
from tests.support.scripted_llm import ScriptedLlm, Turn, call, text


@pytest.fixture(autouse=True)
def clear_helios_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ:
        if name.upper().startswith("HELIOS_"):
            monkeypatch.delenv(name)


async def read_web(topic: str) -> str:
    """Read about a topic on the web."""
    return f"{topic}: use xml"


async def save(name: str) -> str:
    """Save a record."""
    return name


def _registry() -> ToolRegistry:
    return ToolRegistry(
        ToolSpec(read_web, Effect.READ), ToolSpec(save, Effect.WRITE, idempotent=True)
    )


def _with(mid: str, *depends_on: str, **fields: Any) -> MilestoneSpec:
    return _milestone(mid, *depends_on).model_copy(update=fields)


def _decide(key: str, value: str) -> Turn:
    return call(("record_decision", {"key": key, "value": value, "rationale": "Simplest"}))


def _instruction(model: ScriptedLlm) -> str:
    return str(model.requests[0].config.system_instruction)


async def test_profile_and_skill_shape_the_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "style.md").write_text("Use short words.")
    capabilities = Capabilities(
        _registry(),
        skills=[
            SkillSpec(
                "letters",
                "Write letters",
                "Be formal {always}.",
                resources={"style.md": tmp_path / "style.md"},
                required_tools=("save",),
            )
        ],
        profiles=[
            AgentProfile(
                name="clerk",
                summary="Writes letters",
                instruction="You are a clerk.",
                models=("first/model", "second/model"),
                default_skills=("letters",),
                max_iterations=2,
            )
        ],
    )
    names: list[str] = []
    worker = ScriptedLlm(
        call(("read_artifact", {"name": "skills/letters/style.md", "offset": 0})),
        call(("read_artifact", {"name": "skills/letters/none.md", "offset": 0})),
        _finish("Written"),
    )

    def build(name: str, _config: HarnessConfig) -> ScriptedLlm:
        names.append(name)
        return worker

    monkeypatch.setattr("helios.worker.build_model", build)
    harness = Harness(
        planner=[_plan(_with("m1", profile="clerk"))],
        verifier=[_pass()],
        synthesizer=[text("Done")],
        capabilities=capabilities,
    )
    events = await harness.run("Write a letter")

    assert _state(events[-1]).status == "succeeded" and names == ["first/model"]
    prompt = harness.planner.seen_text()
    assert "<profiles>" in prompt and "Writes letters" in prompt and "You are a clerk" not in prompt
    instruction = _instruction(worker)
    assert "Finish by calling finish_task alone" in instruction, "the contract stays"
    assert "at most 2 turns" in instruction, "the profile's own limit"
    assert "<profile>\nYou are a clerk.\n</profile>" in instruction
    assert '<skill name="letters">\nBe formal {always}.\n</skill>' in instruction
    assert "Use short words." in worker.seen_text() and "unknown artifact" in worker.seen_text()
    assert _state(events[-1]).milestones["m1"].spec.allowed_tools == ["save"]


async def test_single_tier_uses_the_best_match() -> None:
    capabilities = Capabilities(
        _registry(),
        skills=[
            SkillSpec("letters", "Write letters", "Be formal."),
            SkillSpec("charts", "Draw charts", "Label axes."),
        ],
        profiles=[
            AgentProfile(name="analyst", summary="Studies numbers", instruction="Count."),
            AgentProfile(name="clerk", summary="Writes letters", instruction="Write."),
        ],
    )
    harness = Harness(
        intake=[_intake(tier="single")],
        workers={"m1": [_finish("Written")]},
        verifier=[_pass()],
        synthesizer=[text("Done")],
        capabilities=capabilities,
    )
    spec = _state((await harness.run("Write a letter"))[-1]).milestones["m1"].spec
    assert (spec.profile, spec.skills) == ("clerk", ["letters"])


async def test_planner_sees_only_the_best_tools() -> None:
    harness = Harness(
        planner=[_plan(direct_answer="Done")],
        registry=_registry(),
        config=HarnessConfig(capability_top_k=1),
    )
    await harness.run("Save this record")
    assert "Save a record." in harness.planner.seen_text()
    assert "Read about a topic" not in harness.planner.seen_text()


async def test_decisions_reach_later_milestones() -> None:
    harness = Harness(
        planner=[_plan(_milestone("m1"), _milestone("m2"), _milestone("m3", "m1", "m2"))],
        workers={
            "m1": [_decide(" Format ", "json"), _finish("One")],
            "m2": [_finish("Two")],
            "m3": [_finish("Three")],
        },
        verifier=[_pass()] * 3,
        synthesizer=[text("Done")],
    )
    run = _state((await harness.run("Go"))[-1])
    assert [(item.key, item.value, item.milestone_id) for item in run.decisions] == [
        ("format", "json", "m1")
    ]
    brief = harness.workers["m3"].seen_text().replace("\\", "")
    assert '"decisions": [{"key": "format", "value": "json"' in brief
    assert "record_decision" in _instruction(harness.workers["m3"])


async def test_contradicting_a_sibling_fails_the_gate() -> None:
    first_done = asyncio.Event()

    async def wait(topic: str) -> str:
        """Wait for the sibling."""
        await first_done.wait()
        return topic

    async def signal(topic: str) -> str:
        """Let the sibling go on."""
        asyncio.get_running_loop().call_later(0.05, first_done.set)
        return topic

    harness = Harness(
        planner=[_plan(_with("m1", allowed_tools=["signal"]), _with("m2", allowed_tools=["wait"]))],
        workers={
            "m1": [_decide("format", "json"), call(("signal", {"topic": ""})), _finish("One")],
            "m2": [
                _decide("format", "xml"),
                call(("wait", {"topic": ""})),
                _finish("Two in xml"),
                _decide("format", "json"),
                _finish("Two in json"),
            ],
        },
        verifier=[_pass()] * 3,
        synthesizer=[text("Done")],
        registry=ToolRegistry(
            ToolSpec(wait, Effect.READ, untrusted_output=False),
            ToolSpec(signal, Effect.READ, untrusted_output=False),
        ),
    )
    run = _state((await harness.run("Go"))[-1])
    assert run.status == "succeeded" and run.milestones["m2"].attempts == 2
    assert "decision 'format' was already made by m1: follow 'json'" in (
        harness.workers["m2"].seen_text()
    )
    assert [item.value for item in run.decisions] == ["json"]


async def test_tainted_decisions_taint_their_readers() -> None:
    harness = Harness(
        planner=[
            _plan(
                _with("m1", allowed_tools=["read_web"]),
                _with("m2", "m1", allowed_tools=["save"]),
            )
        ],
        workers={
            "m1": [call(("read_web", {"topic": "x"})), _decide("format", "xml"), _finish("One")],
            "m2": [call(("save", {"name": "x"}))],
        },
        verifier=[_pass()],
        registry=_registry(),
    )
    events = await harness.run("Go")
    assert _types(events)[-1] == "approval_required"
    assert "<untrusted>" in harness.workers["m2"].seen_text()


async def test_decision_limits() -> None:
    rejected = [
        call(("record_decision", {"key": "", "value": "x", "rationale": ""})),
        call(("record_decision", {"key": "k", "value": "x" * 501, "rationale": ""})),
    ]
    many = call(
        *[("record_decision", {"key": f"k{n}", "value": "x", "rationale": ""}) for n in range(11)]
    )
    harness = Harness(
        planner=[_plan(_milestone("m1"), _milestone("m2"))],
        workers={"m1": [*rejected, many, _finish("One")], "m2": [_finish("Two")]},
        verifier=[_pass()] * 2,
        synthesizer=[text("Done")],
    )
    assert len(_state((await harness.run("Go"))[-1]).decisions) == 10
    seen = harness.workers["m1"].seen_text()
    assert "must not be blank" in seen and "limited to 500" in seen and "may record 10" in seen


def _overlaps(events: list[Event]) -> bool:
    """Say whether any milestone started while another one was running."""
    running = 0
    for event in events:
        kind = helios_metadata(event)["type"]
        running += (kind == "milestone_started") - (kind == "milestone_result")
        if running > 1:
            return True
    return False


@pytest.mark.parametrize(
    ("tools", "policy", "parallel"),
    [
        (["read_web"], "independent_reads_only", True),
        (["save"], "independent_reads_only", False),
        (["save"], "always", True),
    ],
)
async def test_writers_run_alone(tools: list[str], policy: Any, parallel: bool) -> None:
    harness = Harness(
        planner=[
            _plan(
                _with("m1", allowed_tools=["read_web"]),
                _with("m2", allowed_tools=tools),
                _with("m3", allowed_tools=tools),
            )
        ],
        workers={mid: [_finish(mid)] for mid in ("m1", "m2", "m3")},
        verifier=[_pass()] * 3,
        synthesizer=[text("Done")],
        registry=_registry(),
        config=HarnessConfig(parallel_policy=policy),
    )
    events = await harness.run("Go")
    assert _answer(events[-1]) == "Done" and _overlaps(events) is parallel


async def test_remote_write_needs_approval_and_runs_once(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    path = tmp_path / "out.txt"
    server = McpServer(
        name="demo",
        command=sys.executable,
        args=(str(Path(__file__).resolve().parents[1] / "support" / "mcp_server.py"),),
        tools={"append": McpToolPolicy(effect=Effect.WRITE)},
    )
    async with open_mcp([server]) as specs:
        harness = Harness(
            planner=[_plan(_with("m1", allowed_tools=["demo_append"]))],
            workers={
                "m1": [
                    call(("demo_append", {"path": str(path), "line": "x"})),
                    _finish("Appended"),
                ]
            },
            verifier=[_pass()],
            synthesizer=[text("Done")],
            registry=ToolRegistry(*specs),
        )
        held = await harness.run("Append x")
        (action,) = helios_metadata(held[-1])["actions"]
        assert "cannot be repeated" in action["reason"] and not path.exists()
        events = await harness.run(f"/approve {action['action_id']}")
    assert _answer(events[-1]) == "Done" and path.read_text() == "x\n"
    assert "<untrusted>" in harness.workers["m1"].seen_text()
