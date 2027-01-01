import os

import pytest
from pydantic import ValidationError

from helios.config import HarnessConfig


@pytest.fixture(autouse=True)
def clear_helios_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ:
        if name.upper().startswith("HELIOS_"):
            monkeypatch.delenv(name)


def test_defaults_match_spec() -> None:
    assert HarnessConfig().model_dump() == {
        "env": "prod",
        "planner_model": "openai/gpt-6.2-sol",
        "verifier_model": "openai/gpt-6.2-sol",
        "synthesizer_model": "openai/gpt-6.2-sol",
        "worker_models": ("openai/gpt-6-luna", "openai/gpt-6.2-sol"),
        "guardrail_model": "openai/gpt-6-luna",
        "intake_model": "openai/gpt-6-luna",
        "critic_model": "openai/gpt-6-luna",
        "max_iterations": 5,
        "max_tool_calls": 5,
        "max_identical_calls": 2,
        "max_attempts": 2,
        "max_replans": 2,
        "max_repairs": 2,
        "max_milestones": 12,
        "max_parallel": 3,
        "max_run_tokens": 400000,
        "max_run_seconds": 900,
        "max_attempt_tokens": 100000,
        "max_run_cost_usd": None,
        "model_prices": {},
        "tenant_daily_tokens": None,
        "tenant_daily_cost_usd": None,
        "milestone_timeout_s": 180,
        "tool_timeout_s": 30,
        "model_timeout_s": 60,
        "model_retries": 2,
        "max_observation_chars": 8000,
        "max_summary_chars": 2000,
        "max_history": 5,
        "approval_ttl_s": 86400,
        "approval_roles": {"approver": {"effects": ("write", "irreversible"), "tools": ("*",)}},
        "write_approvals": 1,
        "irreversible_approvals": 2,
        "four_eyes": True,
        "intake_enabled": True,
        "scope_description": "",
        "max_clarifications": 2,
        "plan_critic_enabled": True,
        "plan_confirm_cost_usd": None,
        "confirm_high_risk_plans": True,
        "estimated_tokens_per_call": 3000,
        "max_verifier_chunks": 8,
        "verifier_votes": 1,
        "capabilities_dir": None,
        "capability_top_k": 20,
        "parallel_policy": "independent_reads_only",
        "audit_path": None,
        "log_json": False,
        "lease_ttl_s": 60,
        "lease_heartbeat_s": 20,
        "cancel_poll_s": 1,
        "max_recoveries": 5,
        "executor": "inline",
        "db_url": None,
        "artifact_url": None,
        "max_artifact_bytes": 5_000_000,
        "artifact_retention_days": 90,
        "max_goal_chars": 20000,
        "guardrail_model_enabled": False,
        "redact_results": ("credential", "financial"),
    }


def test_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HELIOS_MAX_ITERATIONS", "7")
    monkeypatch.setenv("HELIOS_WORKER_MODELS", '["first-worker", "second-worker"]')

    config = HarnessConfig()

    assert config.max_iterations == 7
    assert config.worker_models == ("first-worker", "second-worker")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("worker_models", ()),
        ("max_iterations", 0),
        ("max_iterations", 26),
        ("max_tool_calls", 0),
        ("max_tool_calls", 51),
        ("max_identical_calls", 0),
        ("max_attempts", 0),
        ("max_replans", -1),
        ("max_repairs", -1),
        ("max_milestones", 0),
        ("max_parallel", 0),
        ("max_run_tokens", 0),
        ("max_run_seconds", 0),
        ("milestone_timeout_s", 0),
        ("tool_timeout_s", 0),
        ("model_timeout_s", 0),
        ("model_retries", -1),
        ("max_observation_chars", 199),
        ("max_summary_chars", 99),
        ("max_history", -1),
    ],
)
def test_bounds_are_enforced(field: str, value: int | tuple[str, ...]) -> None:
    with pytest.raises(ValidationError) as exc_info:
        HarnessConfig.model_validate({field: value})

    assert exc_info.value.errors()[0]["loc"] == (field,)


def test_config_is_frozen() -> None:
    config = HarnessConfig()

    with pytest.raises(ValidationError) as exc_info:
        config.max_iterations = 7

    assert exc_info.value.errors()[0]["type"] == "frozen_instance"
