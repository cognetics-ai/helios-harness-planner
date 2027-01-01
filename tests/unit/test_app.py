import json
import os
import time
from collections.abc import AsyncGenerator
from contextlib import aclosing
from pathlib import Path

import pytest
from google.adk.apps.app import App
from google.adk.cli.utils.agent_loader import AgentLoader

from helios import app as app_module
from helios.app import build_app
from helios.cli import WAITING, main
from helios.config import HarnessConfig
from helios.contracts import Command
from helios.orchestrator import Orchestrator
from helios.service import HarnessEvent, HarnessService
from tests.e2e.test_success import _finish, _milestone, _pass, _plan
from tests.support.harness import Harness
from tests.support.scripted_llm import call, text


@pytest.fixture(autouse=True)
def clear_helios_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ:
        if name.upper().startswith("HELIOS_"):
            monkeypatch.delenv(name)


@pytest.fixture
def cli_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    monkeypatch.setenv("HELIOS_ENV", "dev")  # the local user name counts as an identity only here
    return [
        "--tools",
        "apps.helios_app.tools:demo_registry",
        "--session",
        "demo",
        "--db",
        f"sqlite+aiosqlite:///{tmp_path / 'helios.db'}",
    ]


def test_build_app_wires_everything() -> None:
    from apps.helios_app.tools import demo_registry

    registry = demo_registry()
    config = HarnessConfig(max_iterations=7)
    router = Harness().route

    app = build_app(registry=registry, router=router, config=config)

    assert isinstance(app, App)
    assert app.name == "helios_app"
    assert isinstance(app.root_agent, Orchestrator)
    assert app.root_agent.registry is registry
    assert app.root_agent.config is config
    assert app.root_agent.router is router


def test_cli_run_and_resume(
    cli_options: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    milestone = _milestone("m1")
    milestone.expected_artifacts = ["report.txt"]
    artifact_text = "Report text persisted as a file artifact."
    initial = Harness(
        planner=[_plan(milestone)],
        workers={
            "m1": [
                call(("write_artifact", {"name": "report.txt", "content": artifact_text})),
                call(("finish_task", {"summary": "Report ready", "artifacts": ["report.txt"]})),
            ]
        },
        verifier=[_pass()],
    )
    original_start = HarnessService.start

    async def interrupt_after_settle(
        service: HarnessService, *, user_id: str, session_id: str, goal: str
    ) -> AsyncGenerator[HarnessEvent, None]:
        async with aclosing(
            original_start(service, user_id=user_id, session_id=session_id, goal=goal)
        ) as events:
            async for event in events:
                yield event
                if event.type == "run_settled":
                    return

    with monkeypatch.context() as interrupted:
        interrupted.setattr(HarnessService, "start", interrupt_after_settle)
        interrupted.setattr(app_module, "default_router", lambda config: initial.route)
        assert main(["run", "Prepare the report", *cli_options]) == 1
    progress = capsys.readouterr().out
    assert progress.index("plan_committed") < progress.index("milestone_started")
    assert "run_settled" in progress
    assert "run_finished" not in progress

    resumed = Harness(synthesizer=[text("Here is the finished report.")])
    monkeypatch.setattr(app_module, "default_router", lambda config: resumed.route)
    assert main(["resume", *cli_options]) == 0
    assert resumed.routes == [("synthesizer", 1)]
    assert artifact_text in resumed.synthesizer.seen_text()
    output = capsys.readouterr().out
    assert output.index("run_finished") < output.index("Here is the finished report.")

    direct = Harness(planner=[_plan(direct_answer="The answer is 42.")])
    monkeypatch.setattr(app_module, "default_router", lambda config: direct.route)
    assert main(["run", "What is the answer?", *cli_options]) == 0
    output = capsys.readouterr().out
    assert output.index("run_started") < output.index("The answer is 42.")

    failed = Harness(planner=[text("invalid plan")])
    monkeypatch.setenv("HELIOS_MAX_REPAIRS", "0")
    monkeypatch.setattr(app_module, "default_router", lambda config: failed.route)
    assert main(["run", "Try again", *cli_options]) == 1
    assert "Run failed:" in capsys.readouterr().out


@pytest.mark.parametrize(("reply", "approved"), [("y", True), ("Y", False), ("", False)])
def test_cli_prompts_for_approval(
    cli_options: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    reply: str,
    approved: bool,
) -> None:
    from apps.helios_app import tools

    sent: dict[str, str] = {}
    monkeypatch.setattr(tools, "_SENT", sent)
    args = {"to": "local-reviewers", "body": "Draft summary"}
    harness = Harness(
        planner=[_plan(_milestone("m1", tool="send_message"))],
        workers={"m1": [call(("send_message", args)), _finish("Decision recorded")]},
        verifier=[_pass()],
        synthesizer=[text("The run is complete.")],
    )
    monkeypatch.setattr(app_module, "default_router", lambda config: harness.route)

    def answer(prompt: str) -> str:
        output = capsys.readouterr().out
        assert "send_message" in output
        assert '"to": "local-reviewers"' in output
        assert '"body": "Draft summary"' in output
        assert not sent
        return reply

    monkeypatch.setattr("builtins.input", answer)

    assert main(["run", "Request a demo message", *cli_options]) == 0
    assert list(sent.values()) == (["local-reviewers: Draft summary"] if approved else [])


def test_adk_loader_finds_the_app() -> None:
    apps = Path(__file__).resolve().parents[2] / "apps"

    app = AgentLoader(str(apps)).load_agent("helios_app")

    assert isinstance(app, App)
    assert app.name == "helios_app"
    assert isinstance(app.root_agent, Orchestrator)


def test_cli_operates_an_abandoned_run(
    cli_options: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def stop_early(
        service: HarnessService, *, user_id: str, session_id: str, goal: str
    ) -> AsyncGenerator[HarnessEvent, None]:
        command = Command(kind="start", actor=user_id)
        async with aclosing(service.execute(user_id, session_id, command, goal)) as events:
            yield await anext(events)

    with monkeypatch.context() as patched:
        patched.setattr(HarnessService, "start", stop_early)
        patched.setattr(app_module, "default_router", lambda config: Harness().route)
        assert main(["run", "Go", *cli_options]) == 1
    assert main(["status", *cli_options]) == 0
    assert "planning" in capsys.readouterr().out

    operator = list(cli_options)
    index = operator.index("--session")
    del operator[index : index + 2]
    assert main(["sweeper", "--once", *operator]) == 0
    assert "resumed 0 runs" in capsys.readouterr().out, "the lease has not expired yet"

    later = time.time() + 1000
    monkeypatch.setattr(time, "time", lambda: later)
    sweeper = Harness(planner=[_plan(direct_answer="Recovered")])
    monkeypatch.setattr(app_module, "default_router", lambda config: sweeper.route)
    assert main(["sweeper", "--once", *operator]) == 0
    assert main(["status", *cli_options]) == 0
    assert "Recovered" in capsys.readouterr().out
    assert main(["cleanup", *operator]) == 0
    assert "deleted 0 artifacts" in capsys.readouterr().out


def test_cli_queue_and_cancel(
    cli_options: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HELIOS_EXECUTOR", "queue")
    harness = Harness(planner=[_plan(direct_answer="From the worker")])
    monkeypatch.setattr(app_module, "default_router", lambda config: harness.route)
    operator = list(cli_options)
    index = operator.index("--session")
    del operator[index : index + 2]

    assert main(["status", *cli_options]) == 1
    assert main(["run", "Go", *cli_options]) == 0
    assert "queued" in capsys.readouterr().out
    assert main(["worker", "--once", *operator]) == 0
    assert main(["worker", "--once", *operator]) == 1, "the queue is empty"
    assert main(["status", *cli_options]) == 0
    assert "From the worker" in capsys.readouterr().out
    assert main(["resume", *cli_options]) == 0
    assert main(["approve", "x", *cli_options]) == 0
    assert main(["cancel", *cli_options]) == 1
    assert "there is no active run" in capsys.readouterr().out


def test_cli_needs_a_database_in_production(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HELIOS_ENV", "prod")
    assert main(["status", "--tools", "apps.helios_app.tools:demo_registry"]) == 1
    assert "HELIOS_DB_URL" in capsys.readouterr().err


def test_cli_asks_the_question_and_confirms_the_plan(
    cli_options: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ready = {
        "in_scope": True,
        "intent": "",
        "tier": "plan",
        "risk": "high",
        "missing_info": [],
        "clarifying_question": None,
    }
    harness = Harness(
        intake=[
            text(json.dumps({**ready, "clarifying_question": "Which folder?"})),
            text(json.dumps(ready)),
        ],
        planner=[_plan(_milestone("m1"))],
    )
    monkeypatch.setattr(app_module, "default_router", lambda config: harness.route)
    replies = iter(["", "the old one", "n"])
    prompts = []

    def reply(prompt: str) -> str:
        prompts.append(prompt)
        return next(replies)

    monkeypatch.setattr("builtins.input", reply)

    assert main(["run", "Delete a folder", *cli_options]) == WAITING
    assert "helios answer TEXT --question run" in capsys.readouterr().out
    assert main(["status", *cli_options]) == 0
    assert "question run: Which folder?" in capsys.readouterr().out
    assert main(["resume", *cli_options]) == 1
    output = capsys.readouterr().out
    assert prompts == ["Which folder?\n> ", "Which folder?\n> ", "Approve? [y/N] "]
    assert "model_calls" in output and "the plan was denied" in output
    assert main(["approve-plan", "x", *cli_options]) == 1
    assert main(["answer", "x", *cli_options]) == 1
