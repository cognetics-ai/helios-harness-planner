"""ADK entry point: ``adk web apps`` or ``adk run apps/helios_app``. Works after task T22."""

from helios.app import build_app

from .tools import demo_registry

app = build_app(registry=demo_registry())
