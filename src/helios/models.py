"""Select and build models for harness roles."""

from collections.abc import Sequence
from typing import Literal, Protocol

from google.adk.models import BaseLlm, LLMRegistry
from google.adk.models.lite_llm import LiteLlm

from helios.config import HarnessConfig

Role = Literal[
    "planner", "worker", "verifier", "synthesizer", "guardrail", "intake", "direct", "critic"
]


class ModelRouter(Protocol):
    def __call__(self, role: Role, attempt: int) -> BaseLlm: ...


def build_model(name: str, config: HarnessConfig) -> BaseLlm:
    if "/" not in name:
        return LLMRegistry.new_llm(name)
    return LiteLlm(model=name, num_retries=config.model_retries, timeout=config.model_timeout_s)


def by_attempt(models: Sequence[str], attempt: int) -> str:
    """Pick the model for an attempt. The last one repeats."""
    if attempt < 1:
        raise ValueError("worker attempt must be at least 1")
    return models[min(attempt, len(models)) - 1]


def default_router(config: HarnessConfig) -> ModelRouter:
    role_models: dict[Role, str] = {
        "planner": config.planner_model,
        "verifier": config.verifier_model,
        "synthesizer": config.synthesizer_model,
        "guardrail": config.guardrail_model,
        "intake": config.intake_model,
        "direct": config.intake_model,
        "critic": config.critic_model,
    }

    def route(role: Role, attempt: int) -> BaseLlm:
        if role == "worker":
            model = by_attempt(config.worker_models, attempt)
        else:
            model = role_models[role]

        return build_model(model, config)

    return route
