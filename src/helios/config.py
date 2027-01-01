"""Model names and execution limits for the Helios harness."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class RoleGrant(BaseModel):
    """What one approver role may approve. ``*`` in ``tools`` means every tool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    effects: tuple[Literal["read", "write", "irreversible"], ...]
    tools: tuple[str, ...] = ("*",)


class ModelPrice(BaseModel):
    """US dollars for one million tokens."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input: float = Field(ge=0)
    output: float = Field(ge=0)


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
    intake_model: str = "openai/gpt-6-luna"
    critic_model: str = "openai/gpt-6-luna"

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
    max_attempt_tokens: int = Field(default=100000, ge=1)
    max_run_cost_usd: float | None = Field(default=None, gt=0)
    # Prices change, so none are built in. Keys are the model names used above.
    model_prices: dict[str, ModelPrice] = {}
    tenant_daily_tokens: int | None = Field(default=None, ge=1)
    tenant_daily_cost_usd: float | None = Field(default=None, gt=0)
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

    intake_enabled: bool = True
    # What this deployment is for. Requests outside it are turned away. Empty means anything goes.
    scope_description: str = ""
    max_clarifications: int = Field(default=2, ge=0)
    plan_critic_enabled: bool = True
    plan_confirm_cost_usd: float | None = Field(default=None, ge=0)
    confirm_high_risk_plans: bool = True
    estimated_tokens_per_call: int = Field(default=3000, ge=1)

    # Parts of large artifacts that one gate check may read. 1 judges an excerpt instead.
    max_verifier_chunks: int = Field(default=8, ge=1)
    verifier_votes: int = Field(default=1, ge=1, le=9)

    capabilities_dir: str | None = None
    # How many tools, skills and profiles of each kind the planner sees.
    capability_top_k: int = Field(default=20, ge=1)
    parallel_policy: Literal["independent_reads_only", "always"] = "independent_reads_only"

    audit_path: str | None = None
    log_json: bool = False

    # A run whose lease has expired has lost its process and may be resumed by anyone.
    lease_ttl_s: float = Field(default=60, gt=0)
    lease_heartbeat_s: float = Field(default=20, gt=0)
    cancel_poll_s: float = Field(default=1, gt=0)
    max_recoveries: int = Field(default=5, ge=0)
    executor: Literal["inline", "queue"] = "inline"

    db_url: str | None = None
    artifact_url: str | None = None
    max_artifact_bytes: int = Field(default=5_000_000, ge=1000)
    artifact_retention_days: float = Field(default=90, gt=0)

    max_goal_chars: int = Field(default=20000, ge=1)
    guardrail_model_enabled: bool = False
    # Applied to summaries and replies. Logs, errors and audit records always drop every category.
    redact_results: tuple[Literal["credential", "financial", "email"], ...] = (
        "credential",
        "financial",
    )

    def models(self) -> set[str]:
        """Every model this configuration can route to."""
        return {
            self.planner_model,
            self.verifier_model,
            self.synthesizer_model,
            self.guardrail_model,
            self.intake_model,
            self.critic_model,
            *self.worker_models,
        }

    @model_validator(mode="after")
    def _check_together(self) -> Self:
        if self.lease_heartbeat_s * 2 > self.lease_ttl_s:
            raise ValueError("lease_ttl_s must be at least twice lease_heartbeat_s")
        if self.verifier_votes % 2 == 0:
            raise ValueError("verifier_votes must be odd, so that a vote cannot tie")
        limits = (self.max_run_cost_usd, self.tenant_daily_cost_usd, self.plan_confirm_cost_usd)
        if any(limit is not None for limit in limits):
            unpriced = sorted(self.models() - self.model_prices.keys())
            if unpriced:
                raise ValueError(f"a cost limit needs model_prices for {', '.join(unpriced)}")
        return self
