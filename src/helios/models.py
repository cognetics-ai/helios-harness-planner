"""Select and build models for harness roles."""

from typing import Literal, Protocol

from google.adk.models import BaseLlm, LLMRegistry
from google.adk.models.lite_llm import LiteLlm

from helios.config import HarnessConfig

Role = Literal[
    "planner", "worker", "verifier", "synthesizer", "guardrail", "intake", "direct", "critic"
]


class ModelRouter(Protocol):
    def __call__(self, role: Role, attempt: int) -> BaseLlm: ...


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
            if attempt < 1:
                raise ValueError("worker attempt must be at least 1")
            model = config.worker_models[min(attempt, len(config.worker_models)) - 1]
        else:
            model = role_models[role]

        if "/" not in model:
            return LLMRegistry.new_llm(model)
        return LiteLlm(
            model=model, num_retries=config.model_retries, timeout=config.model_timeout_s
        )

    return route
