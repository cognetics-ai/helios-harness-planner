"""Build the Helios ADK application."""

from google.adk.apps.app import App

from helios.approvals import ApprovalPolicy
from helios.config import HarnessConfig
from helios.guardrails import InputGuardrail, OutputGuardrail
from helios.models import ModelRouter, default_router
from helios.orchestrator import Orchestrator
from helios.telemetry import Telemetry
from helios.tools.registry import ToolRegistry


def build_app(
    *,
    registry: ToolRegistry,
    router: ModelRouter | None = None,
    config: HarnessConfig | None = None,
    policy: ApprovalPolicy | None = None,
    input_guardrails: tuple[InputGuardrail, ...] | None = None,
    output_guardrails: tuple[OutputGuardrail, ...] | None = None,
    telemetry: Telemetry | None = None,
) -> App:
    """Wire the harness. Every argument left out gets the production default for ``config``."""
    config = config if config is not None else HarnessConfig()
    return App(
        name="helios_app",
        root_agent=Orchestrator(
            name="helios",
            config=config,
            registry=registry,
            router=router if router is not None else default_router(config),
            policy=policy,
            input_guardrails=input_guardrails,
            output_guardrails=output_guardrails,
            telemetry=telemetry if telemetry is not None else Telemetry(),
        ),
    )
