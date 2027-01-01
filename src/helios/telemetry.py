"""OpenTelemetry instruments for Helios run metadata and usage."""

from typing import Literal

from opentelemetry import metrics, trace

from helios.models import Role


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
        self._denials = meter.create_counter("helios.denials")
        self._faults = meter.create_counter("helios.harness_faults")
        self._duration = meter.create_histogram("helios.run.duration", unit="s")

    def start_span(
        self,
        kind: Literal["run", "plan", "milestone", "gate"],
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

    def record_run(self, status: str, duration: float) -> None:
        self._runs.add(1, {"status": status})
        self._duration.record(duration, {"status": status})

    def record_attempt(self, outcome: str) -> None:
        self._attempts.add(1, {"outcome": outcome})

    def record_harness_fault(self) -> None:
        self._faults.add(1)

    def record_replan(self) -> None:
        self._replans.add(1)

    def record_tokens(self, role: Role, tokens: int) -> None:
        if tokens:
            self._tokens.add(tokens, {"role": role})

    def record_denials(self, count: int) -> None:
        if count:
            self._denials.add(count, {"role": "worker"})
