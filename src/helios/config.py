"""Model names and execution limits for the Helios harness."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RoleGrant(BaseModel):
    """What one approver role may approve. ``*`` in ``tools`` means every tool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    effects: tuple[Literal["read", "write", "irreversible"], ...]
    tools: tuple[str, ...] = ("*",)


class HarnessConfig(BaseSettings):
    model_config = SettingsConfigDict(frozen=True, env_prefix="HELIOS_", extra="ignore")

    # "dev" is for one person on one machine: one approval is enough and it may be your own.
    env: Literal["dev", "prod"] = "prod"

    planner_model: str = "openai/gpt-6.2-sol"
    verifier_model: str = "openai/gpt-6.2-sol"
    synthesizer_model: str = "openai/gpt-6.2-sol"
    worker_models: tuple[str, ...] = Field(
        default=("openai/gpt-6-luna", "openai/gpt-6.2-sol"), min_length=1
    )
    guardrail_model: str = "openai/gpt-6-luna"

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

    approval_ttl_s: float = Field(default=86400, gt=0)
    approval_roles: dict[str, RoleGrant] = Field(
        default={"approver": RoleGrant(effects=("write", "irreversible"))}
    )
    write_approvals: int = Field(default=1, ge=1)
    irreversible_approvals: int = Field(default=2, ge=1)
    four_eyes: bool = True

    audit_path: str | None = None

    max_goal_chars: int = Field(default=20000, ge=1)
    guardrail_model_enabled: bool = False
    # Applied to summaries and replies. Logs, errors and audit records always drop every category.
    redact_results: tuple[Literal["credential", "financial", "email"], ...] = (
        "credential",
        "financial",
    )
