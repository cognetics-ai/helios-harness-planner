"""Build the Helios ADK application."""

from google.adk.apps.app import App

from helios.approvals import ApprovalPolicy
from helios.capabilities.catalog import Capabilities
from helios.config import HarnessConfig
from helios.guardrails import InputGuardrail, OutputGuardrail
from helios.models import ModelRouter, default_router
from helios.orchestrator import Orchestrator
from helios.stores import CancelSignals, QuotaStore
from helios.telemetry import Telemetry
from helios.tools.registry import ToolRegistry


def build_app(
    *,
    registry: ToolRegistry | None = None,
    capabilities: Capabilities | None = None,
    router: ModelRouter | None = None,
    config: HarnessConfig | None = None,
    policy: ApprovalPolicy | None = None,
    input_guardrails: tuple[InputGuardrail, ...] | None = None,
    output_guardrails: tuple[OutputGuardrail, ...] | None = None,
    telemetry: Telemetry | None = None,
    signals: CancelSignals | None = None,
    quota: QuotaStore | None = None,
) -> App:
    """Wire the harness. Every argument left out gets the production default for ``config``.

    Give either a ``registry`` with tools, or ``capabilities`` with tools, skills and profiles.
    """
    config = config if config is not None else HarnessConfig()
    if (registry is None) == (capabilities is None):
        raise ValueError("give either registry or capabilities")
    if capabilities is None:
        capabilities = Capabilities(registry or ToolRegistry())
    capabilities.check_prices(config)
    if quota is None and (
        config.tenant_daily_tokens is not None or config.tenant_daily_cost_usd is not None
    ):
        raise ValueError("a tenant quota is configured but no QuotaStore was given")
    return App(
        name="helios_app",
        root_agent=Orchestrator(
            name="helios",
            config=config,
            registry=capabilities.tools,
            capabilities=capabilities,
            router=router if router is not None else default_router(config),
            policy=policy,
            input_guardrails=input_guardrails,
            output_guardrails=output_guardrails,
            telemetry=telemetry if telemetry is not None else Telemetry(),
            signals=signals,
            quota=quota,
        ),
    )
