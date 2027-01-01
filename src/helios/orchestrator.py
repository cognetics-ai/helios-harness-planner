"""Drive a Helios run and commit its progress through ADK events."""

import asyncio
import json
import time
from collections.abc import AsyncGenerator, Callable, Coroutine
from contextlib import aclosing
from copy import deepcopy
from datetime import UTC, datetime
from math import inf
from time import monotonic
from typing import Any, Literal, TypeVar
from uuid import uuid4

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.genai import types
from pydantic import Field, SkipValidation

from helios.approvals import PLAN_ACTION, PLAN_SPEC, ApprovalPolicy, default_policy, refusal
from helios.artifacts import ArtifactStore
from helios.budget import RunBudget
from helios.capabilities.catalog import Capabilities
from helios.config import HarnessConfig
from helios.contracts import (
    Actor,
    ApprovalRecord,
    ArtifactRef,
    Command,
    GateDecision,
    HistoryEntry,
    MemoryEntry,
    MilestoneStatus,
    OutcomeStatus,
    PendingAction,
    RunState,
    RunStatus,
    WorkerOutcome,
)
from helios.errors import HarnessFault, RecoverableFault
from helios.guardrails import (
    DefaultOutputGuardrail,
    InputGuardrail,
    OutputGuardrail,
    Verdict,
    default_input_guardrails,
)
from helios.leases import LEASE_KEY, Lease, hold, is_live, read_lease
from helios.logging import log_event
from helios.models import ModelRouter
from helios.plan_review import approval_request, compare_plans
from helios.planning import ready
from helios.redaction import redact
from helios.rendering import untrusted
from helios.runtime import metered
from helios.steps import Steps, classified
from helios.stores import CancelSignals, QuotaStore
from helios.telemetry import Telemetry
from helios.tools.execution import args_sha256, execute
from helios.tools.governed import fit, render_observation
from helios.tools.registry import Effect, ToolRegistry, ToolSpec, tool_version
from helios.transitions import (
    add_answer,
    add_approval,
    apply_plan,
    apply_result,
    ask,
    attach_result,
    claim,
    conflicts,
    decide,
    decide_plan,
    fail,
    hold_plan,
    open_questions,
    recover,
    settle,
    start_attempt,
)

RUN_KEY = "harness:run"
MEMORY_KEY = "harness:global_memory"
HISTORY_KEY = "harness:history"
COMMAND_KEY = "harness:command"
_T = TypeVar("_T")
_TIME_BUDGET_EXHAUSTED = "run time budget exhausted"
_CANCELLED = "cancelled by the user"


CommandKind = Literal["start", "resume", "approve", "deny", "approve_plan", "deny_plan"]


class _CancelRequested(Exception):
    """Someone asked for the run to stop while it was working."""


def parse_command(raw: object, text: str) -> Command:
    if raw is not None:
        return Command.model_validate(raw)
    if text == "/resume":
        return Command(kind="resume")
    if text == "/cancel":
        return Command(kind="cancel")

    verb, _, action_id = text.partition(" ")
    kinds: dict[str, CommandKind] = {
        "/approve": "approve",
        "/deny": "deny",
        "/approve-plan": "approve_plan",
        "/deny-plan": "deny_plan",
    }
    if verb in kinds and action_id and not any(c.isspace() for c in action_id):
        return Command(kind=kinds[verb], action_id=action_id)
    return Command(kind="start")


class Orchestrator(BaseAgent):
    config: HarnessConfig
    registry: ToolRegistry
    router: SkipValidation[ModelRouter]
    telemetry: Telemetry = Field(default_factory=Telemetry, exclude=True, repr=False)
    # Each of these defaults to the production implementation built from ``config``.
    policy: SkipValidation[ApprovalPolicy] | None = Field(default=None, exclude=True, repr=False)
    input_guardrails: SkipValidation[tuple[InputGuardrail, ...]] | None = Field(
        default=None, exclude=True, repr=False
    )
    output_guardrails: SkipValidation[tuple[OutputGuardrail, ...]] | None = Field(
        default=None, exclude=True, repr=False
    )
    signals: SkipValidation[CancelSignals] | None = Field(default=None, exclude=True, repr=False)
    quota: SkipValidation[QuotaStore] | None = Field(default=None, exclude=True, repr=False)
    # Skills and profiles besides the tools in ``registry``.
    capabilities: SkipValidation[Capabilities] | None = Field(
        default=None, exclude=True, repr=False
    )
    clock: Callable[[], float] = Field(default=time.time, exclude=True, repr=False)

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
            shown = details or {}
            milestone = run.milestones.get(shown.get("milestone_id", ""))
            log_event(
                event_type,
                run_id=run.run_id,
                tenant=run.tenant_id,
                status=run.status.value,
                attempt=milestone.attempts if milestone is not None else None,
                tokens=run.tokens,
                **{
                    key: shown.get(key)
                    for key in (
                        "milestone_id",
                        "outcome",
                        "action_id",
                        "tool",
                        "decision",
                        "result",
                    )
                },
            )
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

    def _runs_alone(self, run: RunState, mid: str) -> bool:
        """Two writers, or a writer and a reader, can see each other's half-finished work."""
        if self.config.parallel_policy == "always":
            return False
        return any(
            (spec := self.registry.get(name)) is None or spec.effect != Effect.READ
            for name in run.milestones[mid].spec.allowed_tools
        )

    def _check_decisions(
        self, run: RunState, outcome: WorkerOutcome, gate: GateDecision
    ) -> tuple[WorkerOutcome, GateDecision]:
        """Reject work that contradicts a decision a sibling made while it was running."""
        clashes = conflicts(run, outcome.decisions)
        if not clashes:
            return outcome, gate
        feedback = "\n".join(
            f"decision {item.key!r} was already made by {item.milestone_id}: follow "
            + (untrusted(item.value) if item.tainted else repr(item.value))
            for item in clashes
        )
        tainted = outcome.tainted or any(item.tainted for item in clashes)
        return (
            outcome.model_copy(update={"tainted": tainted}),
            gate.model_copy(update={"passed": False, "feedback": feedback}),
        )

    def _spec(self, action: PendingAction) -> ToolSpec | None:
        return PLAN_SPEC if action.tool == PLAN_ACTION else self.registry.get(action.tool)

    def _refuse(self, run: RunState, command: Command, action: PendingAction) -> str | None:
        """Return why this decision cannot be accepted. Nothing has happened yet when it is."""
        policy = self.policy or default_policy(self.config)
        actor = Actor(id=command.actor, roles=command.roles, tenant_id=command.tenant_id)
        spec = self._spec(action)
        if actor.tenant_id != run.tenant_id:
            return "the run belongs to another tenant"
        if command.kind in ("deny", "deny_plan"):
            allowed = actor.id == run.requested_by or (
                spec is None or policy.can_approve(actor, action, spec)
            )
            return None if allowed else f"actor {actor.id!r} is not allowed to deny {action.tool!r}"
        if spec is None:
            return "the pending tool is no longer registered"
        return refusal(policy, actor, action, spec, version=tool_version(spec), now=self.clock())

    def _record(self, command: Command, action: PendingAction) -> ApprovalRecord:
        return ApprovalRecord(
            action_id=action.action_id,
            tool=action.tool,
            args_sha256=args_sha256(action.args),
            decision="approved" if command.kind in ("approve", "approve_plan") else "denied",
            actor=command.actor,
            decided_at=self.clock(),
        )

    def _is_final_approval(self, action: PendingAction) -> bool:
        policy = self.policy or default_policy(self.config)
        spec = self._spec(action)
        return spec is not None and len(action.approvals) + 1 >= policy.required_approvals(spec)

    async def _decide_action(
        self,
        run: RunState,
        record: ApprovalRecord,
        action: PendingAction,
        store: ArtifactStore | None,
        timeout_s: float,
        *,
        interrupted: bool = False,
    ) -> RunState:
        """Carry out a decision. ``interrupted`` means the call was started once before."""
        label = f"{action.tool} ({action.action_id})"
        if record.decision == "denied":
            return decide(run, record, f"Action {label} was denied. Do not try again.")

        spec: ToolSpec | None = self.registry.get(action.tool)
        if interrupted and (
            spec is None
            or not spec.idempotent
            or (action.tool_version and action.tool_version != tool_version(spec))
        ):
            # Repeating it could do it twice. Only a person can find out what happened.
            record.result = "unknown"
            return decide(
                run,
                record,
                f"Approved action {label} was started, but the process stopped before it replied. "
                "It may have taken effect. Do not try again. Report it as unconfirmed.",
            )
        if spec is None:
            raise HarnessFault(f"tool {action.tool!r} is not registered")
        try:
            async with asyncio.timeout(timeout_s):
                result = await execute(
                    spec,
                    deepcopy(action.args),
                    key=action.action_id,
                    timeout_s=self.config.tool_timeout_s,
                )
        except TimeoutError:
            record.result = "unknown"
            note = (
                f"Approved action {label} was started, but the run ended before it replied. It may "
                "have taken effect. Do not try again."
            )
            return decide(run, record, note)

        artifacts: list[ArtifactRef] = []

        async def spill(text: str) -> str:
            name = f"approved-{action.action_id[:12]}.txt"
            if store is None:
                return "unavailable"
            artifacts.append(
                await store.put(
                    f"{action.milestone_id}.approved",
                    name,
                    fit(text, self.config.max_artifact_bytes),
                )
            )
            return name

        if result["status"] == "ok":
            record.result = "ok"
            try:
                shown = await render_observation(
                    result["data"],
                    untrusted=spec.untrusted_output,
                    limit=self.config.max_observation_chars,
                    spill=spill,
                )
            except RecoverableFault as exc:
                # The effect has happened. Losing its long output must not lose the record of it.
                shown = {"status": "ok", "data": None, "error": str(exc)}
            note = (
                f"Approved action {label} succeeded and returned: "
                f"{json.dumps(shown, ensure_ascii=False)}. Do not try again."
            )
        else:
            record.result = "error"
            note = (
                f"Approved action {label} FAILED: {result['error']}. Do not report it as done. If "
                "the milestone still needs it, request it again, which needs a new approval."
            )
        run = attach_result(
            run, action.action_id, artifacts=artifacts, tainted=spec.untrusted_output
        )
        return decide(run, record, note)

    def _expire_actions(self, run: RunState) -> tuple[RunState, list[str]]:
        """Settle requests that can no longer be approved, so that the worker asks again."""
        expired = []
        for milestone in list(run.milestones.values()):
            action = milestone.pending
            if action is None or (
                run.executing is not None and run.executing.action_id == action.action_id
            ):
                continue
            spec = self.registry.get(action.tool)
            late = action.expires_at is not None and self.clock() >= action.expires_at
            changed = spec is None or (
                bool(action.tool_version) and action.tool_version != tool_version(spec)
            )
            if late or changed:
                record = self._record(Command(kind="deny", actor="harness"), action)
                record.decision = "expired"
                run = decide(
                    run,
                    record,
                    f"The request for {action.tool} was never approved and is no longer valid. It "
                    "did not run. Request it again if the milestone still needs it.",
                )
                expired.append(action.action_id)
        return run, expired

    async def _check_goal(self, goal: str) -> Verdict:
        """Combine the input guardrails. The first block wins and every flag is kept."""
        guardrails = self.input_guardrails
        if guardrails is None:
            guardrails = default_input_guardrails(self.config, self.router)
        flags = []
        for guardrail in guardrails:
            verdict = await guardrail.check(goal)
            if verdict.action == "block":
                return verdict
            if verdict.action == "flag":
                flags.append(verdict.reason)
        return Verdict("flag" if flags else "allow", "; ".join(flags))

    async def _check_reply(self, reply: str, *, tainted: bool) -> Verdict:
        guardrails = self.output_guardrails
        if guardrails is None:
            guardrails = (DefaultOutputGuardrail(self.config),)
        reasons = []
        for guardrail in guardrails:
            verdict = await guardrail.check(reply, tainted=tainted)
            if verdict.action == "block":
                return verdict
            reply = reply if verdict.text is None else verdict.text
            if verdict.reason:
                reasons.append(verdict.reason)
        return Verdict("flag" if reasons else "allow", "; ".join(reasons), reply)

    async def _is_cancelled(self, run: RunState) -> bool:
        if self.signals is None:
            return False
        try:
            return await self.signals.requested_by(run.run_id) is not None
        except Exception as exc:
            # A store outage must not stop healthy runs. The next poll tries again.
            log_event("cancel_poll_failed", run_id=run.run_id, error=type(exc).__name__)
            return False

    async def _bill_tenant(self, run: RunState, budget: RunBudget) -> None:
        """Move new usage to the tenant's shared counter and apply what is left for today."""
        if self.quota is None:
            return
        tokens, cost = budget.take_unbilled()
        day = datetime.fromtimestamp(self.clock(), UTC).date().isoformat()
        try:
            used, spent = await self.quota.add(
                run.tenant_id or "default", day, tokens=tokens, cost_usd=cost
            )
        except Exception as exc:
            raise RecoverableFault(f"quota store failed: {type(exc).__name__}") from exc
        budget.limit_tenant(tokens_used=used, cost_used=spent)

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        with hold() as owner:
            async with aclosing(self._drive(ctx, owner)) as events:
                async for event in events:
                    yield event

    async def _drive(self, ctx: InvocationContext, owner: str) -> AsyncGenerator[Event, None]:
        parts = ctx.user_content.parts if ctx.user_content is not None else None
        goal = "\n".join(part.text for part in parts or () if part.text is not None)
        raw_run = ctx.session.state.get(RUN_KEY)
        saved = RunState.model_validate(raw_run) if raw_run is not None else None

        def reject(reason: str) -> Event:
            return self._event(
                ctx, saved, "command_rejected", changes={COMMAND_KEY: None}, reply=reason
            )

        raw_command = ctx.session.state.get(COMMAND_KEY)
        try:
            command = parse_command(raw_command, goal)
        except ValueError:
            yield reject("invalid harness command")
            return

        active = (
            saved
            if saved is not None and saved.status not in (RunStatus.SUCCEEDED, RunStatus.FAILED)
            else None
        )
        if (
            command.kind == "start"
            and raw_command is None
            and active is not None
            and active.status == RunStatus.AWAITING_INPUT
        ):
            # In a chat, the next message is the answer.
            command = Command(kind="answer", answer=goal, actor=ctx.user_id)
        action = None
        question_id = ""
        memory: dict[str, MemoryEntry] = {}
        if command.kind == "start":
            if active is not None:
                yield reject("a run is active. Resume it, cancel it, or use a new session")
                return
            run = RunState(
                run_id=uuid4().hex,
                goal=goal,
                requested_by=ctx.user_id if raw_command is None else command.actor,
                tenant_id=command.tenant_id,
                command_id=command.id,
            )
        else:
            if active is None:
                yield reject("there is no active run")
                return
            run = active
            if command.kind != "cancel" and run.executing is not None:
                if is_live(read_lease(ctx.session.state), self.clock()):
                    yield reject("an approved action is running. Try again when it has finished")
                    return
                if command.kind == "deny" or (
                    command.kind == "approve" and command.action_id != run.executing.action_id
                ):
                    yield reject("an approved action was interrupted. Resume the run first")
                    return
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
                if reason := self._refuse(run, command, action):
                    yield reject(reason)
                    return
            elif command.kind in ("approve_plan", "deny_plan"):
                plan = run.pending_plan
                if run.status != RunStatus.AWAITING_PLAN_APPROVAL or plan is None:
                    yield reject("the run is not waiting for a plan to be approved")
                    return
                if plan.action_id != command.action_id:
                    yield reject("the plan has changed. Look at it again before you decide")
                    return
                if reason := self._refuse(run, command, plan):
                    yield reject(reason)
                    return
            elif command.kind == "answer":
                questions = open_questions(run)
                if not questions:
                    yield reject("the run is not waiting for an answer")
                    return
                question_id = command.question_id or (
                    next(iter(questions)) if len(questions) == 1 else ""
                )
                if question_id not in questions:
                    yield reject(f"say which question you answer: {', '.join(questions)}")
                    return
                if command.actor != run.requested_by or command.tenant_id != run.tenant_id:
                    yield reject("only the person who started the run can answer")
                    return
                if not command.answer.strip():
                    yield reject("the answer is empty")
                    return
            run.last_command_id = command.id
            memory = {
                mid: MemoryEntry.model_validate(item)
                for mid, item in ctx.session.state.get(MEMORY_KEY, {}).items()
            }

        history = [
            HistoryEntry.model_validate(item) for item in ctx.session.state.get(HISTORY_KEY, [])
        ]
        shown_history = history[-self.config.max_history :] if self.config.max_history else []
        if command.kind == "start":
            # The planner reads this history, so taint passes through it into the plan.
            run.plan_tainted = any(entry.tainted for entry in shown_history)
        running: dict[str, asyncio.Task[tuple[WorkerOutcome, GateDecision | None]]] = {}
        tasks: set[asyncio.Task[Any]] = set()
        capabilities = self.capabilities or Capabilities(self.registry)
        if capabilities.tools is not self.registry:
            raise HarnessFault("registry and capabilities.tools must be the same object")
        steps = Steps(capabilities, self.router, self.config, self.telemetry)
        budget = RunBudget(self.config, tokens=run.tokens, cost_usd=run.cost_usd)
        started_at = monotonic()
        starting_seconds = run.active_seconds
        deadline = started_at + self.config.max_run_seconds - starting_seconds
        first_event = True
        blocked = cancelled = interrupted = False
        record: ApprovalRecord | None = None
        beat_at = inf

        def time_remaining() -> float:
            return max(0.0, deadline - monotonic())

        def budget_failure() -> str | None:
            if reason := budget.exhausted():
                return reason
            if time_remaining() == 0:
                return _TIME_BUDGET_EXHAUSTED
            return None

        def commit(
            event_type: str,
            *,
            changes: dict[str, Any] | None = None,
            details: dict[str, Any] | None = None,
            reply: str | None = None,
            release: bool = False,
        ) -> Event:
            nonlocal first_event, beat_at
            run.active_seconds = starting_seconds + (monotonic() - started_at)
            run.tokens, run.cost_usd = budget.tokens, budget.cost_usd
            changes = {**(changes or {}), LEASE_KEY: None if release else lease()}
            beat_at = monotonic() + self.config.lease_heartbeat_s
            if first_event:
                changes = {**(changes or {}), COMMAND_KEY: None}
                first_event = False
            return self._event(ctx, run, event_type, changes=changes, details=details, reply=reply)

        def lease() -> dict[str, Any]:
            expires_at = self.clock() + self.config.lease_ttl_s
            return Lease(owner=owner, expires_at=expires_at).model_dump()

        def spawn(step: Coroutine[Any, Any, _T]) -> asyncio.Task[_T]:
            task = asyncio.create_task(step)
            tasks.add(task)
            return task

        async def wait(
            *pending: asyncio.Task[Any], stoppable: bool = True
        ) -> AsyncGenerator[Event, None]:
            """Wait for one task. Keep the lease alive and watch for a cancel meanwhile.

            A step that is not ``stoppable`` has its own time limit and is never cut short, because
            it has an effect whose result must be recorded.
            """
            nonlocal beat_at
            poll = self.config.cancel_poll_s if stoppable and self.signals is not None else inf
            while True:
                pause = min(poll, max(0.0, beat_at - monotonic()))
                if stoppable:
                    pause = min(pause, time_remaining())
                done, _ = await asyncio.wait(
                    pending, timeout=pause, return_when=asyncio.FIRST_COMPLETED
                )
                if done:
                    tasks.difference_update(done)
                    return
                if stoppable and time_remaining() == 0:
                    raise TimeoutError
                if stoppable and await self._is_cancelled(run):
                    raise _CancelRequested
                if monotonic() >= beat_at:
                    beat_at = monotonic() + self.config.lease_heartbeat_s
                    yield self._event(
                        ctx,
                        None,
                        "heartbeat",
                        changes={LEASE_KEY: lease()},
                        details={"run_id": run.run_id, "status": run.status.value},
                    )

        run_span = self.telemetry.start_span("run", run_id=run.run_id)
        try:
            if command.kind == "start":
                yield commit("run_started", changes={MEMORY_KEY: {}})
                await self._bill_tenant(run, budget)
                with metered(steps.meter(budget, "guardrail")):
                    check = spawn(classified(self._check_goal(goal)))
                async for beat in wait(check):
                    yield beat
                verdict = check.result()
                if verdict.action != "allow":
                    run.flags = [verdict.reason]
                    if verdict.action == "block":
                        blocked = True
                        run = fail(run, f"the request was blocked: {verdict.reason}")
                    yield commit(
                        "guardrail_triggered",
                        details={
                            "stage": "input",
                            "action": verdict.action,
                            "reason": verdict.reason,
                        },
                    )
            elif command.kind == "cancel":
                cancelled = True
                run = fail(run, _CANCELLED)
            elif command.kind == "resume":
                run = recover(run, max_attempts=self.config.max_attempts)
                run, expired = self._expire_actions(run)
                if command.automatic:
                    self.telemetry.record_recovery()
                    run.recoveries += 1
                    if run.recoveries > self.config.max_recoveries:
                        run = fail(run, "the run stopped its process too many times")
                elif run.executing is None:
                    run.recoveries = 0
                if run.executing is not None:
                    # An approved call had started when the last process stopped.
                    interrupted = True
                    record = run.executing.model_copy(deep=True)
                    action = next(
                        milestone.pending
                        for milestone in run.milestones.values()
                        if milestone.pending is not None
                        and milestone.pending.action_id == record.action_id
                    )
                if run.pending_plan is not None and self.clock() >= (
                    run.pending_plan.expires_at or inf
                ):
                    # Ask again from the start. Earlier approvals were for a request that lapsed.
                    now = self.clock()
                    run.pending_plan.created_at = now
                    run.pending_plan.expires_at = now + self.config.approval_ttl_s
                    run.pending_plan.approvals = []
                yield commit("run_resumed", details={"expired": expired} if expired else None)
            elif command.kind == "answer":
                with metered(steps.meter(budget, "guardrail")):
                    check = spawn(classified(self._check_goal(command.answer)))
                async for beat in wait(check):
                    yield beat
                verdict = check.result()
                if verdict.action != "allow":
                    run.flags.append(verdict.reason)
                    yield commit(
                        "guardrail_triggered",
                        details={
                            "stage": "answer",
                            "action": verdict.action,
                            "reason": verdict.reason,
                        },
                    )
                if verdict.action != "block":
                    run = add_answer(run, question_id, command.answer)
                    yield commit("run_resumed", details={"answered": question_id})
            elif command.kind in ("approve_plan", "deny_plan") and run.pending_plan is not None:
                plan = run.pending_plan
                record = self._record(command, plan)
                is_final = self._is_final_approval(plan)
                run = decide_plan(run, record, final=is_final)
                if run.status == RunStatus.EXECUTING:
                    run.approved_cost_usd = float(plan.args["total_cost_usd"])
                if is_final or record.decision == "denied":
                    self.telemetry.record_approval_wait(
                        record.decision, max(0.0, record.decided_at - plan.created_at)
                    )
                yield commit(
                    "run_resumed",
                    details={
                        "action_id": record.action_id,
                        "tool": record.tool,
                        "decision": record.decision,
                        "actor": record.actor,
                        "final": is_final,
                    },
                )
                record = None
            elif action is not None:
                record = self._record(command, action)
                if await self._is_cancelled(run):
                    raise _CancelRequested
                interrupted = run.executing is not None
                if command.kind == "approve":
                    if self._is_final_approval(action):
                        run = claim(run, record)
                    else:
                        run = add_approval(run, record)
                        action = None
                if action is not None:
                    self.telemetry.record_approval_wait(
                        record.decision, max(0.0, record.decided_at - action.created_at)
                    )
                # This commit is the lock: a stale writer fails here, before the tool can run.
                yield commit(
                    "run_resumed",
                    details={
                        "action_id": record.action_id,
                        "tool": record.tool,
                        "decision": record.decision,
                        "actor": record.actor,
                        "final": action is not None,
                    },
                )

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

            if action is not None and record is not None:
                if reason := budget_failure():
                    run = fail(run, reason)
                else:
                    call = spawn(
                        self._decide_action(
                            run, record, action, store, time_remaining(), interrupted=interrupted
                        )
                    )
                    async for beat in wait(call, stoppable=False):
                        yield beat
                    run = call.result()
                    yield commit(
                        "run_settled",
                        details={
                            "action_id": record.action_id,
                            "tool": record.tool,
                            "decision": record.decision,
                            "result": record.result,
                        },
                    )

            while run.status in (RunStatus.PLANNING, RunStatus.EXECUTING, RunStatus.SYNTHESIZING):
                await self._bill_tenant(run, budget)
                if await self._is_cancelled(run):
                    raise _CancelRequested
                if reason := budget_failure():
                    run = fail(run, reason)
                    break

                if run.status == RunStatus.PLANNING:
                    before = run
                    planning = spawn(
                        classified(steps.draft(run, memory, shown_history, budget, run_span))
                    )
                    async for beat in wait(planning):
                        yield beat
                    decision, draft = planning.result()
                    if reason := budget_failure():
                        run = fail(run, reason)
                        break
                    if draft is None:
                        run = fail(run, "the request is outside what this assistant is for")
                        break
                    run.intake = run.intake or decision
                    if draft.clarifying_question is not None:
                        question = redact(draft.clarifying_question, self.config.redact_results)
                        run = ask(run, question)
                        break
                    run = apply_plan(run, draft)
                    if draft.milestones:
                        # In the same commit as the plan, or a crash could start it unapproved.
                        request = approval_request(run, self.config, now=self.clock())
                        run = run if request is None else hold_plan(run, request)
                    shown: dict[str, Any] = {"milestones": list(run.milestones)}
                    if decision is not None and decision.tier != "plan" and not before.replans:
                        shown["tier"] = decision.tier
                    yield commit("plan_committed", details=shown)
                    if before.replans:
                        yield commit("plan_revised", details=compare_plans(before, run))
                    continue

                if store is None:
                    run = fail(run, "the parent runner has no artifact service")
                    break

                if run.status == RunStatus.SYNTHESIZING:
                    writing = spawn(
                        classified(steps.synthesize(run, memory, store, budget, run_span))
                    )
                    async for beat in wait(writing):
                        yield beat
                    answer = writing.result()
                    if reason := budget_failure():
                        run = fail(run, reason)
                        break
                    run.final_answer = answer
                    run.status = RunStatus.SUCCEEDED
                    break

                free_slots = self.config.max_parallel - len(running)
                for mid in ready(run.milestones)[:free_slots]:
                    if running and (
                        self._runs_alone(run, mid)
                        or any(self._runs_alone(run, other) for other in running)
                    ):
                        # Stop here rather than skip it, or later readers could starve a writer.
                        break
                    run = start_attempt(run, mid)
                    yield commit("milestone_started", details={"milestone_id": mid})
                    if time_remaining() == 0:
                        raise TimeoutError
                    snapshot = run.model_copy(deep=True)
                    memory_snapshot = {
                        name: entry.model_copy(deep=True) for name, entry in memory.items()
                    }
                    running[mid] = spawn(
                        steps.run_attempt(snapshot, mid, memory_snapshot, store, budget, run_span)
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

                async for beat in wait(*running.values()):
                    yield beat
                for mid in sorted(mid for mid, task in running.items() if task.done()):
                    outcome, gate = running.pop(mid).result()
                    if (
                        outcome.status == OutcomeStatus.NEEDS_INPUT
                        and run.questions_asked >= self.config.max_clarifications
                    ):
                        # A sibling used the last question while this one was running.
                        outcome = outcome.model_copy(
                            update={
                                "status": OutcomeStatus.BLOCKED,
                                "detail": f"no more questions may be asked: {outcome.question}",
                            }
                        )
                    if gate is not None and gate.passed:
                        outcome, gate = self._check_decisions(run, outcome, gate)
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
        except _CancelRequested:
            cancelled = True
            run = fail(run, _CANCELLED)
        except RecoverableFault as exc:
            run = fail(run, str(exc))
        except HarnessFault as exc:
            self.telemetry.record_harness_fault()
            run = fail(run, redact(f"harness fault: {exc}"))
        except TimeoutError:
            run = fail(run, _TIME_BUDGET_EXHAUSTED)
        finally:
            try:
                for task in tasks:
                    task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                self.telemetry.end_span(run_span, outcome=run.status.value, tokens=budget.tokens)

        if run.status == RunStatus.PAUSED:
            pending = [item.pending for item in run.milestones.values() if item.pending is not None]
            yield commit(
                "approval_required",
                details={"actions": [action.model_dump(mode="json") for action in pending]},
                reply="\n".join(f"{action.action_id}: {action.reason}" for action in pending),
                release=True,
            )
            return

        if run.status == RunStatus.AWAITING_INPUT:
            asked = open_questions(run)
            yield commit(
                "input_required",
                details={"questions": asked},
                reply="\n".join(asked.values())
                if len(asked) == 1
                else "\n".join(f"{name}: {text}" for name, text in asked.items()),
                release=True,
            )
            return
        if run.status == RunStatus.AWAITING_PLAN_APPROVAL and run.pending_plan is not None:
            plan = run.pending_plan
            yield commit(
                "plan_approval_required",
                details={
                    "action_id": plan.action_id,
                    "reason": plan.reason,
                    "estimate": plan.args["estimate"],
                    "milestones": plan.args["milestones"],
                    "expires_at": plan.expires_at,
                },
                reply="\n".join(
                    [
                        f"Plan {plan.action_id} needs approval: {plan.reason}",
                        *(f"{item['id']}: {item['title']}" for item in plan.args["milestones"]),
                    ]
                ),
                release=True,
            )
            return

        try:
            await self._bill_tenant(run, budget)
        except RecoverableFault as exc:
            # The work is done. Losing its bill must not lose its result.
            log_event("quota_update_failed", run_id=run.run_id, error=str(exc))

        details: dict[str, Any] = {"cancelled": True} if cancelled else {}
        tainted = run.plan_tainted or any(m.tainted for m in run.milestones.values())
        if run.status == RunStatus.SUCCEEDED:
            try:
                verdict = await classified(self._check_reply(run.final_answer, tainted=tainted))
            except (HarnessFault, RecoverableFault):
                # Fail closed: an unchecked reply is not released.
                self.telemetry.record_harness_fault()
                verdict = Verdict("block", "the output check did not complete")
            if verdict.action == "block":
                run.final_answer = ""
                run = fail(run, f"the reply was withheld: {verdict.reason}")
            else:
                run.final_answer = verdict.text or ""
            if verdict.action != "allow":
                details = {"guardrail": verdict.action, "guardrail_reason": verdict.reason}

        reply = (
            run.final_answer if run.status == RunStatus.SUCCEEDED else f"Run failed: {run.failure}"
        )
        if not blocked:
            history.append(HistoryEntry(goal=run.goal[:1000], answer=reply[:2000], tainted=tainted))
        recent = history[-self.config.max_history :] if self.config.max_history else []
        final = commit(
            "run_finished",
            changes={HISTORY_KEY: [entry.model_dump(mode="json") for entry in recent]},
            details=details,
            reply=reply,
            release=True,
        )
        self.telemetry.record_run(
            run.status.value, run.active_seconds, tokens=run.tokens, cost_usd=run.cost_usd
        )
        yield final
