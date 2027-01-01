"""The steps of a run that call a model. Each one is traced, metered and free of run state."""

from collections.abc import Awaitable, Mapping, Sequence
from functools import partial
from typing import TypeVar

from opentelemetry import trace
from opentelemetry.trace import Span

from helios.artifacts import ArtifactStore
from helios.budget import RoleMeter, RunBudget
from helios.capabilities.catalog import Capabilities
from helios.config import HarnessConfig
from helios.contracts import (
    GateDecision,
    HistoryEntry,
    IntakeDecision,
    MemoryEntry,
    OutcomeStatus,
    PlanCritique,
    PlanDraft,
    RunState,
    WorkerOutcome,
)
from helios.errors import RecoverableFault, classify
from helios.gate import evaluate
from helios.intake import answer_directly, route_request, single_milestone
from helios.models import ModelRouter, Role
from helios.plan_review import critique_plan
from helios.planner import make_plan
from helios.runtime import metered
from helios.structured import RoleFailed
from helios.synthesizer import synthesize
from helios.telemetry import Telemetry
from helios.worker import run_worker

_T = TypeVar("_T")


async def classified(step: Awaitable[_T]) -> _T:
    """Await one agent step. Whatever escapes it belongs to one of the two fault families."""
    try:
        return await step
    except Exception as exc:
        fault = classify(exc)
        if fault is exc:
            raise
        raise fault from exc


class Steps:
    """Return results to the orchestrator, which alone changes and commits the run."""

    def __init__(
        self,
        capabilities: Capabilities,
        router: ModelRouter,
        config: HarnessConfig,
        telemetry: Telemetry,
    ) -> None:
        self.capabilities = capabilities
        self.router = router
        self.config = config
        self.telemetry = telemetry

    def meter(self, budget: RunBudget, role: Role) -> RoleMeter:
        return RoleMeter(budget, partial(self.telemetry.record_usage, role))

    async def plan(
        self,
        run: RunState,
        memory: Mapping[str, MemoryEntry],
        history: Sequence[HistoryEntry],
        budget: RunBudget,
        parent: Span,
        *,
        rejected: PlanDraft | None = None,
        issues: Sequence[str] = (),
    ) -> PlanDraft:
        with (
            self.telemetry.span(
                "plan", run_id=run.run_id, attempt=run.replans + 1, parent=parent
            ) as span,
            metered(self.meter(budget, "planner")),
        ):
            try:
                draft, span.tokens = await make_plan(
                    run,
                    memory,
                    history,
                    registry=self.capabilities.tools,
                    capabilities=self.capabilities,
                    router=self.router,
                    config=self.config,
                    rejected=rejected,
                    issues=issues,
                )
            except RoleFailed as exc:
                span.tokens = exc.tokens
                raise
            span.outcome = "succeeded"
            return draft

    async def route(
        self,
        run: RunState,
        history: Sequence[HistoryEntry],
        budget: RunBudget,
        parent: Span,
    ) -> IntakeDecision | None:
        """Classify the request. Intake saves work, so if it fails the run takes the full path."""
        with (
            self.telemetry.span("intake", run_id=run.run_id, parent=parent) as span,
            metered(self.meter(budget, "intake")),
        ):
            try:
                offered = await self.capabilities.search(run.goal, self.config.capability_top_k)
                tools = self.capabilities.tools.catalog(offered.tools)
                decision, span.tokens = await route_request(
                    run, history, tools, router=self.router, config=self.config
                )
            except RecoverableFault as exc:
                span.tokens = exc.tokens if isinstance(exc, RoleFailed) else 0
                self.telemetry.record_intake("error")
                return None
            span.outcome = decision.tier
            self.telemetry.record_intake(decision.tier)
            return decision

    async def direct(
        self, run: RunState, history: Sequence[HistoryEntry], budget: RunBudget, parent: Span
    ) -> PlanDraft | None:
        with (
            self.telemetry.span("direct", run_id=run.run_id, parent=parent) as span,
            metered(self.meter(budget, "direct")),
        ):
            try:
                text, span.tokens = await answer_directly(run, history, router=self.router)
            except RoleFailed as exc:
                span.tokens = exc.tokens
                return None
            span.outcome = "succeeded"
            return PlanDraft(direct_answer=text, assumptions=[], milestones=[])

    async def critique(
        self, run: RunState, draft: PlanDraft, budget: RunBudget, parent: Span
    ) -> PlanCritique | None:
        """Get a second opinion on a plan. It is advice, so a failure changes nothing."""
        with (
            self.telemetry.span("critique", run_id=run.run_id, parent=parent) as span,
            metered(self.meter(budget, "critic")),
        ):
            try:
                critique, span.tokens = await critique_plan(
                    run, draft, router=self.router, config=self.config
                )
            except RoleFailed as exc:
                span.tokens = exc.tokens
                self.telemetry.record_plan_review("error")
                return None
            span.outcome = "passed" if critique.covers_goal else "failed"
            self.telemetry.record_plan_review(span.outcome)
            return critique

    async def single(self, run: RunState) -> PlanDraft:
        """Give one worker the best matching capabilities."""
        query = "\n".join([run.goal, *(item.answer for item in run.clarifications)])
        offered = await self.capabilities.search(query, self.config.capability_top_k)
        # With no planner to choose, take only skills that match and whose tools are on offer.
        skills = [
            name
            for name in offered.matched_skills[:3]
            if set(self.capabilities.skills[name].required_tools) <= set(offered.tools)
        ]
        profile = next(iter(offered.matched_profiles), None)
        draft = single_milestone(run, offered.tools, profile=profile, skills=skills)
        return self.capabilities.expand(draft)

    async def draft(
        self,
        run: RunState,
        memory: Mapping[str, MemoryEntry],
        history: Sequence[HistoryEntry],
        budget: RunBudget,
        parent: Span,
    ) -> tuple[IntakeDecision | None, PlanDraft | None]:
        """Take the simplest path that fits: an answer, one worker, or a reviewed plan.

        The draft is None only when the request is out of scope.
        """
        decision = run.intake
        first = run.replans == 0
        if decision is None and first and self.config.intake_enabled:
            decision = await self.route(run, history, budget, parent)
        if decision is not None and first and run.intake is None:
            if self.config.scope_description and not decision.in_scope:
                return decision, None
            if decision.clarifying_question is not None:
                question = decision.clarifying_question
                return None, PlanDraft(
                    direct_answer=None, assumptions=[], milestones=[], clarifying_question=question
                )
            if decision.tier == "direct" and decision.risk != "high":
                direct = await self.direct(run, history, budget, parent)
                if direct is not None:
                    return decision, direct
            if decision.tier == "single":
                return decision, await self.single(run)

        draft = await self.plan(run, memory, history, budget, parent)
        if (
            not draft.milestones
            or not self.config.plan_critic_enabled
            or not self.config.max_repairs
        ):
            return decision, draft
        critique = await self.critique(run, draft, budget, parent)
        if critique is None or critique.covers_goal:
            return decision, draft
        try:
            return decision, await self.plan(
                run, memory, history, budget, parent, rejected=draft, issues=critique.issues
            )
        except RoleFailed:
            # The first draft was valid. One reviewer's doubt is no reason to have no plan.
            return decision, draft

    async def synthesize(
        self,
        run: RunState,
        memory: Mapping[str, MemoryEntry],
        store: ArtifactStore,
        budget: RunBudget,
        parent: Span,
    ) -> str:
        with (
            self.telemetry.span("synthesis", run_id=run.run_id, parent=parent) as span,
            metered(self.meter(budget, "synthesizer")),
        ):
            try:
                answer, span.tokens = await synthesize(
                    run, memory, store=store, router=self.router, config=self.config
                )
            except RoleFailed as exc:
                span.tokens = exc.tokens
                raise
            span.outcome = "succeeded"
            return answer

    async def evaluate_attempt(
        self,
        run: RunState,
        mid: str,
        outcome: WorkerOutcome,
        store: ArtifactStore,
        budget: RunBudget,
        parent: Span,
    ) -> GateDecision:
        milestone = run.milestones[mid]
        with (
            self.telemetry.span(
                "gate",
                run_id=run.run_id,
                milestone_id=mid,
                attempt=milestone.attempts,
                parent=parent,
            ) as span,
            metered(self.meter(budget, "verifier")),
        ):
            try:
                gate = await evaluate(
                    milestone.spec,
                    outcome,
                    store=store,
                    router=self.router,
                    config=self.config,
                    approved=milestone.carryover,
                )
            except RoleFailed as exc:
                span.tokens = exc.tokens
                raise
            span.tokens = gate.tokens
            span.outcome = "passed" if gate.passed else "failed"
            self.telemetry.record_gate(milestone.spec.acceptance_criteria, gate)
            return gate

    async def run_attempt(
        self,
        run: RunState,
        mid: str,
        memory: Mapping[str, MemoryEntry],
        store: ArtifactStore,
        budget: RunBudget,
        parent: Span,
    ) -> tuple[WorkerOutcome, GateDecision | None]:
        status = "interrupted"
        try:
            with self.telemetry.span(
                "milestone",
                run_id=run.run_id,
                milestone_id=mid,
                attempt=run.milestones[mid].attempts,
                parent=parent,
                default=status,
            ) as span:
                with metered(self.meter(budget, "worker")):
                    outcome = await run_worker(
                        run,
                        mid,
                        memory,
                        registry=self.capabilities.tools,
                        capabilities=self.capabilities,
                        store=store,
                        router=self.router,
                        config=self.config,
                        budget=budget,
                    )
                span.tokens, span.outcome = outcome.tokens, outcome.status.value
                status = span.outcome
                self.telemetry.record_denials(
                    sum(entry.status == "denied" for entry in outcome.ledger)
                )
                gate = None
                if outcome.status == OutcomeStatus.FINISHED:
                    try:
                        gate = await classified(
                            self.evaluate_attempt(
                                run, mid, outcome, store, budget, trace.get_current_span()
                            )
                        )
                    except RoleFailed as exc:
                        status = span.outcome = OutcomeStatus.ERROR.value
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
            self.telemetry.record_attempt(status)
