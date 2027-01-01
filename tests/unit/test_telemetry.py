import logging
import os
from collections.abc import Iterator

import pytest
from google.adk.telemetry import tracing
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import Histogram, InMemoryMetricReader, Sum
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from helios.config import HarnessConfig, ModelPrice
from helios.telemetry import Telemetry
from helios.tools.registry import Effect, ToolRegistry, ToolSpec
from tests.e2e.test_success import _answer, _finish, _milestone, _pass, _plan, _state
from tests.support.harness import Harness
from tests.support.scripted_llm import call, text


@pytest.fixture(autouse=True)
def clear_helios_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ:
        if name.upper().startswith("HELIOS_"):
            monkeypatch.delenv(name)


@pytest.fixture
def capture() -> Iterator[tuple[Telemetry, InMemorySpanExporter, InMemoryMetricReader]]:
    spans = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(spans))
    reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[reader])
    try:
        yield (
            Telemetry(tracer_provider=tracer_provider, meter_provider=meter_provider),
            spans,
            reader,
        )
    finally:
        meter_provider.shutdown()
        tracer_provider.shutdown()


async def test_span_tree_for_a_run(
    capture: tuple[Telemetry, InMemorySpanExporter, InMemoryMetricReader],
) -> None:
    telemetry, exporter, _ = capture
    harness = Harness(
        planner=[_plan(_milestone("m1"))],
        workers={"m1": [_finish("Source reviewed")]},
        verifier=[_pass()],
        synthesizer=[text("The source was reviewed")],
    )
    harness.agent.telemetry = telemetry

    events = await harness.run("Review a source")

    run = _state(events[-1])
    items = exporter.get_finished_spans()
    assert len(items) == 5
    spans = {span.name: span for span in items}
    assert set(spans) == {
        "helios.run",
        "helios.plan",
        "helios.milestone",
        "helios.gate",
        "helios.synthesis",
    }
    root = spans["helios.run"]
    plan = spans["helios.plan"]
    milestone = spans["helios.milestone"]
    gate = spans["helios.gate"]
    assert root.parent is None
    assert plan.parent == milestone.parent == spans["helios.synthesis"].parent == root.context
    assert gate.parent == milestone.context
    for span in items:
        assert span.attributes is not None
        assert span.attributes["helios.run_id"] == run.run_id
    assert root.attributes is not None and root.attributes["helios.outcome"] == "succeeded"
    assert root.attributes["helios.tokens"] == run.tokens == 60
    assert plan.attributes is not None and plan.attributes["helios.tokens"] == 15
    for span, outcome in [(milestone, "finished"), (gate, "passed")]:
        assert span.attributes is not None
        assert span.attributes["helios.milestone_id"] == "m1"
        assert span.attributes["helios.attempt"] == 1
        assert span.attributes["helios.outcome"] == outcome
        assert span.attributes["helios.tokens"] == 15


async def test_metrics_are_counted(
    capture: tuple[Telemetry, InMemorySpanExporter, InMemoryMetricReader],
) -> None:
    telemetry, _, reader = capture

    async def collect(query: str) -> str:
        """Collect a local source."""
        return query

    harness = Harness(
        planner=[_plan(_milestone("m1", tool="collect")), _plan(_milestone("m2"))],
        workers={
            "m1": [
                call(("collect", {"query": "first"})),
                call(("collect", {"query": "second"})),
                call(("report_blocked", {"reason": "Need another source"})),
            ],
            "m2": [_finish("Found another source")],
        },
        verifier=[_pass()],
        synthesizer=[text("Found a source")],
        config=HarnessConfig(max_replans=1, max_tool_calls=1),
        registry=ToolRegistry(ToolSpec(collect, Effect.READ)),
    )
    harness.agent.telemetry = telemetry

    events = await harness.run("Find a source")

    assert _state(events[-1]).status == "succeeded"
    data = reader.get_metrics_data()
    assert data is not None
    instruments = {
        metric.name: metric.data
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    for name, count in {
        "runs": 1,
        "attempts": 2,
        "replans": 1,
        "tokens": 120,
        "denials": 1,
    }.items():
        measurement = instruments[f"helios.{name}"]
        assert isinstance(measurement, Sum)
        assert sum(point.value for point in measurement.data_points) == count
    token_counts = instruments["helios.tokens"]
    assert isinstance(token_counts, Sum)
    assert {point.attributes["role"]: point.value for point in token_counts.data_points} == {
        "planner": 30,
        "worker": 60,
        "verifier": 15,
        "synthesizer": 15,
    }
    duration = instruments["helios.run.duration"]
    assert isinstance(duration, Histogram)
    assert sum(point.count for point in duration.data_points) == 1
    assert all(
        set(point.attributes)
        <= {"role", "status", "outcome", "model", "kind", "result", "decision"}
        for instrument in instruments.values()
        for point in instrument.data_points
    )


async def test_no_content_in_telemetry(
    capture: tuple[Telemetry, InMemorySpanExporter, InMemoryMetricReader],
    caplog: pytest.LogCaptureFixture,
) -> None:
    telemetry, exporter, reader = capture
    goal = "private-goal-marker"
    argument = "private-tool-argument-marker"
    observation = "private-observation-marker"
    summary = "private-summary-marker"

    async def collect(query: str) -> str:
        """Collect a private source."""
        assert query == argument
        return observation

    harness = Harness(
        planner=[_plan(_milestone("m1", tool="collect"))],
        workers={"m1": [call(("collect", {"query": argument})), _finish(summary)]},
        verifier=[_pass()],
        synthesizer=[text("Finished")],
        registry=ToolRegistry(ToolSpec(collect, Effect.READ)),
    )
    harness.agent.telemetry = telemetry

    with caplog.at_level(logging.DEBUG):
        events = await harness.run(goal)

    assert _state(events[-1]).status == "succeeded"
    assert goal in harness.planner.seen_text()
    assert observation in harness.workers["m1"].seen_text()
    assert summary in harness.verifier.seen_text()
    spans = exporter.get_finished_spans()
    data = reader.get_metrics_data()
    assert spans and data is not None
    telemetry_text = "\n".join([*(span.to_json() for span in spans), data.to_json(), caplog.text])
    for marker in (goal, argument, observation, summary):
        assert marker not in telemetry_text


async def test_noop_without_an_sdk() -> None:
    tracer_provider = trace.get_tracer_provider()
    meter_provider = metrics.get_meter_provider()
    harness = Harness(planner=[_plan(direct_answer="Plain answer")])

    events = await harness.run("Say hello")

    assert _answer(events[-1]) == "Plain answer"
    assert trace.get_tracer_provider() is tracer_provider
    assert metrics.get_meter_provider() is meter_provider


async def test_adk_spans_nest_under_the_helios_step_that_caused_them(
    capture: tuple[Telemetry, InMemorySpanExporter, InMemoryMetricReader],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    telemetry, exporter, _ = capture
    # What ADK's tracer resolves to once the host installs a global provider.
    monkeypatch.setattr(tracing.tracer, "_real_tracer", telemetry._tracer, raising=False)
    harness = Harness(
        planner=[_plan(_milestone("m1"))],
        workers={"m1": [_finish("Done")]},
        verifier=[_pass()],
        synthesizer=[text("Done")],
    )
    harness.agent.telemetry = telemetry

    await harness.run("Go")

    spans = {span.context.span_id: span for span in exporter.get_finished_spans()}

    def owner(span: ReadableSpan) -> str:
        while span.parent is not None:
            span = spans[span.parent.span_id]
            if span.name.startswith("helios."):
                return span.name
        return "none"

    owners = {
        role: owner(span)
        for span in spans.values()
        for role in ("planner", "worker", "verifier", "synthesizer")
        if span.name == f"invoke_agent {role}"
    }
    assert owners == {
        "planner": "helios.plan",
        "worker": "helios.milestone",
        "verifier": "helios.gate",
        "synthesizer": "helios.synthesis",
    }


async def test_cost_criteria_and_approval_metrics(
    capture: tuple[Telemetry, InMemorySpanExporter, InMemoryMetricReader],
) -> None:
    telemetry, _, reader = capture

    async def publish() -> str:
        """Publish."""
        return "ok"

    config = HarnessConfig(
        model_prices={
            name: ModelPrice(input=1, output=1) for name in ("scripted", "scripted_worker")
        }
    )
    harness = Harness(
        planner=[_plan(_milestone("m1", tool="publish"))],
        workers={"m1": [call(("publish", {})), _finish("Done")]},
        verifier=[_pass()],
        synthesizer=[text("Done")],
        registry=ToolRegistry(ToolSpec(publish, Effect.IRREVERSIBLE, idempotent=True)),
        config=config,
    )
    harness.agent.telemetry = telemetry

    paused = await harness.run("Go")
    (action,) = paused[-1].custom_metadata["helios"]["actions"]
    events = await harness.run(f"/approve {action['action_id']}")

    run = _state(events[-1])
    assert run.tokens == 75 and run.cost_usd == pytest.approx(75 / 1_000_000)
    data = reader.get_metrics_data()
    assert data is not None
    points = {
        metric.name: list(metric.data.data_points)
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    assert sum(point.value for point in points["helios.cost"]) == pytest.approx(run.cost_usd)
    (criterion,) = points["helios.gate.criteria"]
    assert dict(criterion.attributes) == {"kind": "semantic", "result": "passed"}
    (wait,) = points["helios.approval.wait"]
    assert dict(wait.attributes) == {"decision": "approved"} and wait.count == 1
    assert sum(point.count for point in points["helios.model.duration"]) == 5
    (cost,) = points["helios.run.cost"]
    assert cost.sum == pytest.approx(run.cost_usd)
