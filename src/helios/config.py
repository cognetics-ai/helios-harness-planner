"""Model names and execution limits for the Helios harness."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class HarnessConfig(BaseSettings):
    model_config = SettingsConfigDict(frozen=True, env_prefix="HELIOS_", extra="ignore")

    planner_model: str = "openai/gpt-6.2-sol"
    verifier_model: str = "openai/gpt-6.2-sol"
    synthesizer_model: str = "openai/gpt-6.2-sol"
    worker_models: tuple[str, ...] = Field(
        default=("openai/gpt-6-luna", "openai/gpt-6.2-sol"), min_length=1
    )

    max_iterations: int = Field(default=5, ge=1, le=25)
    max_tool_calls: int = Field(default=5, ge=1, le=50)
    max_identical_calls: int = Field(default=2, ge=1)
    max_attempts: int = Field(default=2, ge=1)
    max_replans: int = Field(default=2, ge=0)
    max_repairs: int = Field(default=2, ge=0)
    max_milestones: int = Field(default=12, ge=1)
    max_parallel: int = Field(default=3, ge=1)
    max_run_tokens: int = Field(default=400000, ge=1)
    max_run_seconds: float = Field(default=900, gt=0)
    milestone_timeout_s: float = Field(default=180, gt=0)
    tool_timeout_s: float = Field(default=30, gt=0)
    model_timeout_s: float = Field(default=60, gt=0)
    model_retries: int = Field(default=2, ge=0)
    max_observation_chars: int = Field(default=8000, ge=200)
    max_summary_chars: int = Field(default=2000, ge=100)
    max_history: int = Field(default=5, ge=0)
