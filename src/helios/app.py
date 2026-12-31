"""Build the Helios ADK application."""

from google.adk.apps.app import App

from helios.config import HarnessConfig
from helios.models import ModelRouter, default_router
from helios.orchestrator import Orchestrator
from helios.tools.registry import ToolRegistry


def build_app(
    *,
    registry: ToolRegistry,
    router: ModelRouter | None = None,
    config: HarnessConfig | None = None,
) -> App:
    config = config if config is not None else HarnessConfig()
    return App(
        name="helios_app",
        root_agent=Orchestrator(
            name="helios",
            config=config,
            registry=registry,
            router=router if router is not None else default_router(config),
        ),
    )
