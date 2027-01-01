"""Drive a Helios run and commit its progress through ADK events."""

import asyncio
import json
from collections.abc import AsyncGenerator, Awaitable, Mapping, Sequence
from copy import deepcopy
from time import monotonic
from typing import Any, TypeVar
from uuid import uuid4

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.genai import types
from opentelemetry.trace import Span
from pydantic import Field, SkipValidation

from helios.artifacts import ArtifactStore
from helios.config import HarnessConfig
from helios.contracts import (
    ApprovalRecord,
    Command,
    GateDecision,
    HistoryEntry,
    MemoryEntry,
    MilestoneStatus,
    OutcomeStatus,
    PendingAction,
    PlanDraft,
    RunState,
    RunStatus,
    WorkerOutcome,
)
from helios.errors import HarnessFault, RecoverableFault, classify
from helios.gate import evaluate
from helios.models import ModelRouter
from helios.planner import make_plan
from helios.planning import ready
from helios.structured import RoleFailed
from helios.synthesizer import synthesize
from helios.telemetry import Telemetry
from helios.tools.execution import args_sha256, execute
from helios.tools.registry import ToolRegistry
from helios.transitions import (
    apply_plan,
    apply_result,
    decide,
    fail,
    recover,
    settle,
    start_attempt,
)
from helios.worker import run_worker

RUN_KEY = "harness:run"
MEMORY_KEY = "harness:global_memory"
HISTORY_KEY = "harness:history"
COMMAND_KEY = "harness:command"
_T = TypeVar("_T")
_TIME_BUDGET_EXHAUSTED = "run time budget exhausted"


async def _classified(step: Awaitable[_T]) -> _T:
    """Await one agent step. Whatever escapes it belongs to one of the two fault families."""
    try:
        return await step
    except Exception as exc:
        fault = classify(exc)
        if fault is exc:
            raise
        raise fault from exc


def parse_command(raw: object, text: str) -> Command:
    if raw is not None:
        return Command.model_validate(raw)
    if text == "/resume":
        return Command(kind="resume")
    if text == "/cancel":
        return Command(kind="cancel")

    verb, _, action_id = text.partition(" ")
    if verb in ("/approve", "/deny") and action_id and not any(c.isspace() for c in action_id):
        return Command(kind="approve" if verb == "/approve" else "deny", action_id=action_id)
    return Command(kind="start")


class Orchestrator(BaseAgent):
    config: HarnessConfig
    registry: ToolRegistry
    router: SkipValidation[ModelRouter]
    telemetry: Telemetry = Field(default_factory=Telemetry, exclude=True, repr=False)

    def _event(
        self,
        ctx: InvocationContext,
        run: RunState | None,
        event_type: str,
        *,
        changes: dict[str, Any] | None = None,
        details: dict[str, Any] | None = None,
        reply: str | None = None,
    ) -> Event:
        delta = dict(changes or {})
        if run is not None:
            delta[RUN_KEY] = run.model_dump(mode="json")
        return Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            actions=EventActions(state_delta=delta),
            custom_metadata={
                "helios": {
                    "type": event_type,
                    "run_id": run.run_id if run is not None else None,
                    "status": run.status.value if run is not None else None,
                    **(details or {}),
                }
            },
            content=None
            if reply is None
            else types.Content(role="model", parts=[types.Part(text=reply)]),
        )

    async def _decide_action(
        self, run: RunState, command: Command, action: PendingAction
    ) -> RunState:
        record = ApprovalRecord(
            action_id=action.action_id,
            tool=action.tool,
            args_sha256=args_sha256(action.args),
            decision="approved" if command.kind == "approve" else "denied",
            actor=command.actor,
        )
        if command.kind == "approve":
            result = await execute(
                self.registry[action.tool],
                deepcopy(action.args),
                key=action.action_id,
                timeout_s=self.config.tool_timeout_s,
            )
            output = json.dumps(result, ensure_ascii=False, default=str)
            note = (
                f"Approved action {action.tool} ({action.action_id}) returned: {output}. "
                "Do not try again."
            )
        else:
            note = f"Action {action.tool} ({action.action_id}) was denied. Do not try again."
        return decide(run, record, note)

    async def _plan(
        self,
        run: RunState,
        memory: Mapping[str, MemoryEntry],
        history: Sequence[HistoryEntry],
        parent: Span,
    ) -> tuple[PlanDraft, int]:
        span = self.telemetry.start_span(
            "plan", run_id=run.run_id, attempt=run.replans + 1, parent=parent
        )
        tokens, status = 0, "error"
        try:
            draft, tokens = await make_plan(
                run, memory, history, registry=self.registry, router=self.router, config=self.config
            )
            status = "succeeded"
            return draft, tokens
        except RoleFailed as exc:
            tokens = exc.tokens
            raise
        finally:
            self.telemetry.end_span(span, outcome=status, tokens=tokens)
            self.telemetry.record_tokens("planner", tokens)

    async def _evaluate_attempt(
        self, run: RunState, mid: str, outcome: WorkerOutcome, store: ArtifactStore, parent: Span
    ) -> GateDecision:
        milestone = run.milestones[mid]
        span = self.telemetry.start_span(
            "gate", run_id=run.run_id, milestone_id=mid, attempt=milestone.attempts, parent=parent
        )
        tokens, status = 0, "error"
        try:
            gate = await evaluate(
                milestone.spec, outcome, store=store, router=self.router, config=self.config
            )
            tokens = gate.tokens
            status = "passed" if gate.passed else "failed"
            return gate
        except RoleFailed as exc:
            tokens = exc.tokens
            raise
        finally:
            self.telemetry.end_span(span, outcome=status, tokens=tokens)
            self.telemetry.record_tokens("verifier", tokens)

    async def _run_attempt(
        self,
        run: RunState,
        mid: str,
        memory: Mapping[str, MemoryEntry],
        store: ArtifactStore,
        parent: Span,
    ) -> tuple[WorkerOutcome, GateDecision | None]:
        span = self.telemetry.start_span(
            "milestone",
            run_id=run.run_id,
            milestone_id=mid,
            attempt=run.milestones[mid].attempts,
            parent=parent,
        )
        tokens, status = 0, "interrupted"
        try:
            outcome = await run_worker(
                run,
                mid,
                memory,
                registry=self.registry,
                store=store,
                router=self.router,
                config=self.config,
            )
            tokens, status = outcome.tokens, outcome.status.value
            self.telemetry.record_tokens("worker", tokens)
            self.telemetry.record_denials(sum(entry.status == "denied" for entry in outcome.ledger))
            gate = None
            if outcome.status == OutcomeStatus.FINISHED:
                try:
                    gate = await _classified(self._evaluate_attempt(run, mid, outcome, store, span))
                except RoleFailed as exc:
                    status = OutcomeStatus.ERROR.value
                    outcome = outcome.model_copy(
                        update={
                            "status": OutcomeStatus.ERROR,
                            "detail": str(exc),
                            "tokens": outcome.tokens + exc.tokens,
                        }
                    )
            elif outcome.status == OutcomeStatus.BUDGET_EXHAUSTED and not outcome.detail:
                outcome = outcome.model_copy(
                    update={"detail": "worker exhausted its attempt budget without finishing"}
                )
            return outcome, gate
        finally:
            self.telemetry.end_span(span, outcome=status, tokens=tokens)
            self.telemetry.record_attempt(status)

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        parts = ctx.user_content.parts if ctx.user_content is not None else None
        goal = "\n".join(part.text for part in parts or () if part.text is not None)
        raw_run = ctx.session.state.get(RUN_KEY)
        saved = RunState.model_validate(raw_run) if raw_run is not None else None

        def reject(reason: str) -> Event:
            return self._event(
                ctx, saved, "command_rejected", changes={COMMAND_KEY: None}, reply=reason
            )

        try:
            command = parse_command(ctx.session.state.get(COMMAND_KEY), goal)
        except ValueError:
            yield reject("invalid harness command")
            return

        active = (
            saved
            if saved is not None and saved.status not in (RunStatus.SUCCEEDED, RunStatus.FAILED)
            else None
        )
        action = None
        memory: dict[str, MemoryEntry] = {}
        if command.kind == "start":
            if active is not None:
                yield reject("a run is active. Resume it, cancel it, or use a new session")
                return
            run = RunState(run_id=uuid4().hex, goal=goal)
        else:
            if active is None:
                yield reject("there is no active run")
                return
            run = active
            if command.kind in ("approve", "deny"):
                if run.status != RunStatus.PAUSED:
                    yield reject("the run is not paused for approval")
                    return
                action = next(
                    (
                        milestone.pending
                        for milestone in run.milestones.values()
                        if milestone.status == MilestoneStatus.AWAITING_APPROVAL
                        and milestone.pending is not None
                        and milestone.pending.action_id == command.action_id
                    ),
                    None,
                )
                if action is None:
                    yield reject("no pending action matches the requested ID")
                    return
                if command.kind == "approve" and action.tool not in self.registry:
                    yield reject("the pending tool is no longer registered")
                    return
            memory = {
                mid: MemoryEntry.model_validate(item)
                for mid, item in ctx.session.state.get(MEMORY_KEY, {}).items()
            }

        history = [
            HistoryEntry.model_validate(item) for item in ctx.session.state.get(HISTORY_KEY, [])
        ]
        running: dict[str, asyncio.Task[tuple[WorkerOutcome, GateDecision | None]]] = {}
        started_at = monotonic()
        starting_seconds = run.active_seconds
        deadline = started_at + self.config.max_run_seconds - starting_seconds
        first_event = True

        def time_remaining() -> float:
            return max(0.0, deadline - monotonic())

        def budget_failure() -> str | None:
            if run.tokens >= self.config.max_run_tokens:
                return "run token budget exhausted"
            if time_remaining() == 0:
                return _TIME_BUDGET_EXHAUSTED
            return None

        def commit(
            event_type: str,
            *,
            changes: dict[str, Any] | None = None,
            details: dict[str, Any] | None = None,
            reply: str | None = None,
        ) -> Event:
            nonlocal first_event
            run.active_seconds = starting_seconds + (monotonic() - started_at)
            if first_event:
                changes = {**(changes or {}), COMMAND_KEY: None}
                first_event = False
            return self._event(ctx, run, event_type, changes=changes, details=details, reply=reply)

        run_span = self.telemetry.start_span("run", run_id=run.run_id)
        try:
            if command.kind == "start":
                yield commit("run_started", changes={MEMORY_KEY: {}})
            elif command.kind == "cancel":
                run = fail(run, "cancelled by the user")
            else:
                if command.kind == "resume":
                    run = recover(run, max_attempts=self.config.max_attempts)
                yield commit("run_resumed")

            store = (
                ArtifactStore(
                    ctx.artifact_service,
                    app_name=ctx.app_name,
                    user_id=ctx.user_id,
                    session_id=ctx.session.id,
                    run_id=run.run_id,
                )
                if ctx.artifact_service is not None
                else None
            )

            if action is not None:
                if reason := budget_failure():
                    run = fail(run, reason)
                else:
                    async with asyncio.timeout(time_remaining()):
                        run = await self._decide_action(run, command, action)
                    yield commit("run_settled")

            while run.status in (RunStatus.PLANNING, RunStatus.EXECUTING, RunStatus.SYNTHESIZING):
                if reason := budget_failure():
                    run = fail(run, reason)
                    break

                if run.status == RunStatus.PLANNING:
                    async with asyncio.timeout(time_remaining()):
                        draft, tokens = await _classified(
                            self._plan(run, memory, history, run_span)
                        )
                    run.tokens += tokens
                    if reason := budget_failure():
                        run = fail(run, reason)
                        break
                    run = apply_plan(run, draft)
                    yield commit("plan_committed", details={"milestones": list(run.milestones)})
                    continue

                if store is None:
                    run = fail(run, "the parent runner has no artifact service")
                    break

                if run.status == RunStatus.SYNTHESIZING:
                    try:
                        async with asyncio.timeout(time_remaining()):
                            answer, tokens = await _classified(
                                synthesize(
                                    run, memory, store=store, router=self.router, config=self.config
                                )
                            )
                    except RoleFailed as exc:
                        self.telemetry.record_tokens("synthesizer", exc.tokens)
                        raise
                    self.telemetry.record_tokens("synthesizer", tokens)
                    run.tokens += tokens
                    if reason := budget_failure():
                        run = fail(run, reason)
                        break
                    run.final_answer = answer
                    run.status = RunStatus.SUCCEEDED
                    break

                free_slots = self.config.max_parallel - len(running)
                for mid in ready(run.milestones)[:free_slots]:
                    run = start_attempt(run, mid)
                    yield commit("milestone_started", details={"milestone_id": mid})
                    if time_remaining() == 0:
                        raise TimeoutError
                    snapshot = run.model_copy(deep=True)
                    memory_snapshot = {
                        name: entry.model_copy(deep=True) for name, entry in memory.items()
                    }
                    running[mid] = asyncio.create_task(
                        self._run_attempt(snapshot, mid, memory_snapshot, store, run_span)
                    )

                if not running:
                    run = settle(run, max_replans=self.config.max_replans)
                    if run.status == RunStatus.FAILED:
                        # Persist terminal failure together with the reply and history.
                        break
                    if run.status == RunStatus.PLANNING:
                        self.telemetry.record_replan()
                    yield commit("run_settled")
                    continue

                finished, _ = await asyncio.wait(
                    running.values(), timeout=time_remaining(), return_when=asyncio.FIRST_COMPLETED
                )
                if not finished:
                    raise TimeoutError
                for mid in sorted(mid for mid, task in running.items() if task in finished):
                    outcome, gate = running.pop(mid).result()
                    run = apply_result(
                        run, mid, outcome, gate, max_attempts=self.config.max_attempts
                    )
                    milestone = run.milestones[mid]
                    changes = {}
                    if milestone.status == MilestoneStatus.PASSED:
                        memory[mid] = MemoryEntry(
                            milestone_id=mid,
                            title=milestone.spec.title,
                            summary=outcome.summary,
                            artifacts=outcome.artifacts,
                            tainted=outcome.tainted,
                        )
                        changes[MEMORY_KEY] = {
                            name: entry.model_dump(mode="json") for name, entry in memory.items()
                        }
                    yield commit(
                        "milestone_result",
                        changes=changes,
                        details={
                            "milestone_id": mid,
                            "outcome": outcome.status.value,
                            "turns": outcome.turns,
                            "tool_calls": len(outcome.ledger),
                        },
                    )
        except RoleFailed as exc:
            run.tokens += exc.tokens
            run = fail(run, str(exc))
        except RecoverableFault as exc:
            run = fail(run, str(exc))
        except HarnessFault as exc:
            self.telemetry.record_harness_fault()
            run = fail(run, f"harness fault: {exc}")
        except TimeoutError:
            run = fail(run, _TIME_BUDGET_EXHAUSTED)
        finally:
            try:
                for task in running.values():
                    task.cancel()
                if running:
                    await asyncio.gather(*running.values(), return_exceptions=True)
            finally:
                self.telemetry.end_span(run_span, outcome=run.status.value, tokens=run.tokens)

        if run.status == RunStatus.PAUSED:
            pending = [item.pending for item in run.milestones.values() if item.pending is not None]
            yield commit(
                "approval_required",
                details={"actions": [action.model_dump(mode="json") for action in pending]},
                reply="\n".join(f"{action.action_id}: {action.reason}" for action in pending),
            )
            return

        reply = (
            run.final_answer if run.status == RunStatus.SUCCEEDED else f"Run failed: {run.failure}"
        )
        history.append(HistoryEntry(goal=run.goal[:1000], answer=reply[:2000]))
        recent = history[-self.config.max_history :] if self.config.max_history else []
        final = commit(
            "run_finished",
            changes={HISTORY_KEY: [entry.model_dump(mode="json") for entry in recent]},
            reply=reply,
        )
        self.telemetry.record_run(run.status.value, run.active_seconds)
        yield final
