import ast
import asyncio
import os
import random
from collections import Counter
from importlib.util import resolve_name
from itertools import count
from pathlib import Path

import pytest
from google.adk.events import Event
from google.adk.models import LlmRequest, LlmResponse

from helios.config import HarnessConfig
from helios.contracts import MilestoneStatus, RunState, RunStatus
from helios.orchestrator import MEMORY_KEY, RUN_KEY
from tests.e2e.test_failure import _blocked, _rejection
from tests.e2e.test_success import _finish, _milestone, _pass, _plan, _state
from tests.support.harness import Harness, helios_metadata
from tests.support.scripted_llm import Turn, text

_SRC = Path(__file__).resolve().parents[2] / "src"
_IMPORT_ROWS = (
    ("errors",),
    ("config",),
    ("contracts",),
    ("schemas",),
    ("planning",),
    ("transitions",),
    ("leases",),
    ("budget",),
    ("stores", "sqlstores"),
    ("redaction",),
    ("logging",),
    ("artifacts",),
    ("models",),
    ("runtime",),
    ("rendering",),
    ("structured",),
    ("capabilities.tools",),
    ("tools.registry",),
    ("tools.egress",),
    ("tools.execution",),
    ("approvals",),
    ("guard",),
    ("tools.governed",),
    ("tools.control",),
    ("capabilities.skills", "capabilities.profiles", "capabilities.retriever"),
    ("capabilities.catalog",),
    ("capabilities.mcp",),
    ("capabilities.manifest",),
    ("intake", "plan_review"),
    ("planner", "worker", "gate", "synthesizer"),
    ("guardrails",),
    ("telemetry",),
    ("steps",),
    ("audit",),
    ("orchestrator",),
    ("service",),
    ("executor", "storage"),
    ("sweeper",),
    ("app", "cli"),
)


@pytest.fixture(autouse=True)
def clear_helios_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ:
        if name.upper().startswith("HELIOS_"):
            monkeypatch.delenv(name)


def _make_random_run(rng: random.Random) -> Harness:
    config = HarnessConfig(
        max_milestones=9,
        max_attempts=rng.randint(1, 3),
        max_replans=rng.randint(0, 2),
        max_parallel=rng.randint(1, 3),
        max_iterations=rng.randint(1, 3),
        max_run_seconds=5,
    )
    planner: list[Turn] = []
    workers: dict[str, list[Turn]] = {}
    ids = count(1)
    for _ in range(config.max_replans + 1):
        earlier: list[str] = []
        plan = []
        for _ in range(rng.randint(1, 3)):
            mid = f"m{next(ids)}"
            dependencies = [candidate for candidate in earlier if rng.random() < 0.5]
            plan.append(_milestone(mid, *dependencies))
            earlier.append(mid)
            worker_turns: list[Turn] = [
                _finish(f"Verified evidence for {mid}"),
                _finish(f"Missing evidence for {mid}"),
                _blocked("The source is inaccessible"),
                text("Stopped without finishing"),
                RuntimeError("Model failed"),
            ]
            workers[mid] = rng.choices(worker_turns, weights=[6, 2, 1, 2, 1], k=config.max_attempts)
        planner.append(_plan(*plan))

    def verdict(request: LlmRequest) -> LlmResponse:
        summary = next(
            part.text
            for content in request.contents
            for part in content.parts or ()
            if part.text and "<summary>" in part.text
        )
        if "<summary>\nMissing evidence" in summary:
            return _rejection("The worker found no source evidence")
        return _pass()

    return Harness(
        planner=planner,
        workers=workers,
        verifier=[verdict] * (len(workers) * config.max_attempts),
        synthesizer=[text("Verified evidence summarized")],
        config=config,
    )


def _check_commits(events: list[Event], harness: Harness) -> RunState:
    passed: set[str] = set()
    memory: dict[str, object] = {}
    attempts: Counter[str] = Counter()
    config = harness.agent.config
    run_id = _state(events[0]).run_id

    for event in events:
        details, run = helios_metadata(event), _state(event)
        assert run.run_id == run_id
        if details["type"] == "milestone_started":
            mid = details["milestone_id"]
            assert mid not in passed, f"passed milestone {mid} ran again"
            attempts[mid] += 1
            assert run.milestones[mid].attempts == attempts[mid] <= config.max_attempts
        if details["type"] == "milestone_result":
            assert details["turns"] <= config.max_iterations + 1

        now_passed = {
            mid
            for mid, milestone in run.milestones.items()
            if milestone.status == MilestoneStatus.PASSED
        }
        assert passed <= now_passed, f"lost passed milestones {passed - now_passed}"
        passed = now_passed
        memory = event.actions.state_delta.get(MEMORY_KEY, memory)
        assert set(memory) == passed

    assert helios_metadata(events[-1])["type"] == "run_finished"
    terminal = _state(events[-1])
    assert terminal.status in (RunStatus.SUCCEEDED, RunStatus.FAILED)
    if terminal.status == RunStatus.SUCCEEDED:
        assert terminal.final_answer
        assert passed == set(terminal.milestones)
    else:
        assert terminal.failure
    assert terminal.replans <= config.max_replans
    assert sum(attempts.values()) <= config.max_milestones * config.max_attempts * (
        config.max_replans + 1
    )
    assert terminal.tokens <= config.max_run_tokens
    assert terminal.active_seconds <= config.max_run_seconds
    for mid, model in harness.workers.items():
        assert len(model.requests) <= attempts[mid] * (config.max_iterations + 1)
    return terminal


@pytest.mark.parametrize("seed", range(200), ids=lambda seed: f"seed-{seed}")
async def test_random_runs_hold_invariants(seed: int) -> None:
    rng = random.Random(seed)
    harness = _make_random_run(rng)
    commit_points = ("plan_committed", "milestone_started", "milestone_result", "run_settled")
    crashes = rng.choices(commit_points, k=rng.randint(0, 3))
    current = harness
    events: list[Event] = []
    message = "Verify the source material"
    try:
        async with asyncio.timeout(5):
            for stop_at in [*crashes, None]:
                segment = await current.run(message, stop_after=stop_at)
                events.extend(segment)
                event_type = helios_metadata(segment[-1])["type"]
                if event_type == "run_finished":
                    break
                assert event_type == stop_at
                current = Harness(
                    session_service=harness.session_service,
                    artifact_service=harness.artifact_service,
                    config=harness.agent.config,
                )
                current.agent.router = harness.route
                message = "/resume"

        terminal = _check_commits(events, harness)
        session = await current.session()
        assert RunState.model_validate(session.state[RUN_KEY]) == terminal
        assert set(session.state[MEMORY_KEY]) == {
            mid
            for mid, milestone in terminal.milestones.items()
            if milestone.status == MilestoneStatus.PASSED
        }
    except Exception:
        print(f"T23 random run failed with seed={seed}, crash points={crashes}")
        raise


def test_import_direction() -> None:
    rows = {
        f"helios.{module}": index
        for index, modules in enumerate(_IMPORT_ROWS)
        for module in modules
    }
    violations = []
    for source in sorted((_SRC / "helios").rglob("*.py")):
        module = ".".join(source.relative_to(_SRC).with_suffix("").parts)
        if module not in rows:
            continue
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imports = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    base = resolve_name("." * node.level + base, module.rpartition(".")[0])
                imports = [base, *(f"{base}.{item.name}" for item in node.names)]
            else:
                continue
            for imported in imports:
                if imported in rows and rows[imported] > rows[module]:
                    violations.append(
                        f"{source.relative_to(_SRC)}:{node.lineno} imports {imported}"
                    )
    assert not violations, "Imports from later spec rows:\n" + "\n".join(violations)


def test_no_direct_state_writes() -> None:
    violations = []
    for source in sorted(_SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Attribute | ast.Subscript) or not isinstance(
                node.ctx, ast.Store | ast.Del
            ):
                continue
            target: ast.expr = node
            while isinstance(target, ast.Subscript):
                target = target.value
            if (
                isinstance(target, ast.Attribute)
                and target.attr == "state"
                and isinstance(target.value, ast.Attribute)
                and target.value.attr == "session"
            ):
                violations.append(f"{source.relative_to(_SRC)}:{node.lineno}")
    assert not violations, "Direct session state writes:\n" + "\n".join(violations)
