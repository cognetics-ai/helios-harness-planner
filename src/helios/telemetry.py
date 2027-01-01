"""OpenTelemetry instruments for Helios run metadata and usage."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

from opentelemetry import metrics, trace

from helios.budget import Usage
from helios.contracts import Criterion, GateDecision
from helios.models import Role


class SpanResult:
    """What a step reports about itself before its span ends."""

    def __init__(self, outcome: str) -> None:
        self.outcome = outcome
        self.tokens = 0


class Telemetry:
    def __init__(
        self,
        *,
        tracer_provider: trace.TracerProvider | None = None,
        meter_provider: metrics.MeterProvider | None = None,
    ) -> None:
        # Without an explicit provider, use the process-wide one. It is a no-op until an SDK is set.
        self._tracer = trace.get_tracer("helios", tracer_provider=tracer_provider)
        meter = metrics.get_meter("helios", meter_provider=meter_provider)
        self._runs = meter.create_counter("helios.runs")
        self._attempts = meter.create_counter("helios.attempts")
        self._replans = meter.create_counter("helios.replans")
        self._tokens = meter.create_counter("helios.tokens")
        self._cost = meter.create_counter("helios.cost", unit="USD")
        self._denials = meter.create_counter("helios.denials")
        self._faults = meter.create_counter("helios.harness_faults")
        self._criteria = meter.create_counter("helios.gate.criteria")
        self._recoveries = meter.create_counter("helios.recoveries")
        self._disputes = meter.create_counter("helios.gate.disputes")
        self._intake = meter.create_counter("helios.intake")
        self._reviews = meter.create_counter("helios.plan.reviews")
        self._duration = meter.create_histogram("helios.run.duration", unit="s")
        self._run_tokens = meter.create_histogram("helios.run.tokens")
        self._run_cost = meter.create_histogram("helios.run.cost", unit="USD")
        self._model_seconds = meter.create_histogram("helios.model.duration", unit="s")
        self._approval_wait = meter.create_histogram("helios.approval.wait", unit="s")

    def start_span(
        self,
        kind: str,
        *,
        run_id: str,
        parent: trace.Span | None = None,
        milestone_id: str | None = None,
        attempt: int | None = None,
    ) -> trace.Span:
        attributes: dict[str, str | int] = {"helios.run_id": run_id}
        if milestone_id is not None:
            attributes["helios.milestone_id"] = milestone_id
        if attempt is not None:
            attributes["helios.attempt"] = attempt
        context = trace.set_span_in_context(parent if parent is not None else trace.INVALID_SPAN)
        return self._tracer.start_span(f"helios.{kind}", context=context, attributes=attributes)

    def end_span(self, span: trace.Span, *, outcome: str, tokens: int) -> None:
        span.set_attribute("helios.outcome", outcome)
        span.set_attribute("helios.tokens", tokens)
        span.end()

    @contextmanager
    def span(
        self,
        kind: Literal["intake", "direct", "plan", "critique", "milestone", "gate", "synthesis"],
        *,
        run_id: str,
        parent: trace.Span,
        milestone_id: str | None = None,
        attempt: int | None = None,
        default: str = "error",
    ) -> Iterator[SpanResult]:
        """Make a span current for one step, so that ADK's own spans nest under it.

        Never hold it across a ``yield`` to the runner: the caller may resume in another context.
        """
        span = self.start_span(
            kind, run_id=run_id, parent=parent, milestone_id=milestone_id, attempt=attempt
        )
        result = SpanResult(default)
        # Exception text may quote goals or tool output, so it stays out of the trace.
        with trace.use_span(
            span, end_on_exit=True, record_exception=False, set_status_on_exception=False
        ):
            try:
                yield result
            finally:
                span.set_attribute("helios.outcome", result.outcome)
                span.set_attribute("helios.tokens", result.tokens)

    def record_run(self, status: str, duration: float, *, tokens: int, cost_usd: float) -> None:
        self._runs.add(1, {"status": status})
        self._duration.record(duration, {"status": status})
        self._run_tokens.record(tokens, {"status": status})
        self._run_cost.record(cost_usd, {"status": status})

    def record_attempt(self, outcome: str) -> None:
        self._attempts.add(1, {"outcome": outcome})

    def record_harness_fault(self) -> None:
        self._faults.add(1)

    def record_replan(self) -> None:
        self._replans.add(1)

    def record_intake(self, tier: str) -> None:
        self._intake.add(1, {"kind": tier})

    def record_plan_review(self, result: str) -> None:
        self._reviews.add(1, {"result": result})

    def record_recovery(self) -> None:
        self._recoveries.add(1)

    def record_approval_wait(self, decision: str, seconds: float) -> None:
        self._approval_wait.record(seconds, {"decision": decision})

    def record_gate(self, criteria: list[Criterion], gate: GateDecision) -> None:
        if gate.disputed:
            self._disputes.add(len(gate.disputed))
        kinds = {criterion.id: criterion.kind for criterion in criteria}
        for item in gate.judgements:
            self._criteria.add(
                1,
                {
                    "kind": kinds.get(item.criterion_id, "unknown"),
                    "result": "passed" if item.passed else "failed",
                },
            )

    def record_usage(self, role: Role, usage: Usage) -> None:
        labels = {"role": role, "model": usage.model}
        if usage.tokens:
            self._tokens.add(usage.tokens, labels)
        if usage.cost_usd:
            self._cost.add(usage.cost_usd, labels)
        self._model_seconds.record(usage.seconds, labels)

    def record_denials(self, count: int) -> None:
        if count:
            self._denials.add(count, {"role": "worker"})
