import pytest
from google.adk.agents import LlmAgent
from google.genai import types
from pydantic import ValidationError

from helios.budget import RoleMeter, RunBudget, Usage
from helios.config import HarnessConfig, ModelPrice
from helios.contracts import OutcomeStatus
from helios.errors import HarnessFault
from helios.guard import AttemptGuard
from helios.runtime import metered, run_isolated
from tests.support.scripted_llm import ScriptedLlm, call, text


def _usage(
    prompt: int, output: int, thinking: int = 0
) -> types.GenerateContentResponseUsageMetadata:
    return types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt,
        candidates_token_count=output,
        thoughts_token_count=thinking,
        total_token_count=prompt + output + thinking,
    )


def _priced(**fields: object) -> HarnessConfig:
    names = HarnessConfig().models() | {"m"}
    prices = {name: ModelPrice(input=1, output=10) for name in names}
    return HarnessConfig(model_prices=prices, **fields)  # type: ignore[arg-type]


def test_cost_counts_thinking_as_output() -> None:
    budget = RunBudget(_priced())
    cost = budget.charge("m", _usage(1_000_000, 100_000, thinking=100_000))

    assert cost == pytest.approx(1 + 2)
    assert budget.cost_usd == cost and budget.tokens == 1_200_000


def test_limits_stop_the_run() -> None:
    budget = RunBudget(_priced(max_run_tokens=100, max_run_cost_usd=0.001))
    assert budget.exhausted() is None
    budget.charge("m", _usage(50, 10))
    assert budget.exhausted() is None
    budget.charge("m", _usage(50, 0))
    assert budget.exhausted() == "run token budget exhausted"

    budget = RunBudget(_priced(max_run_cost_usd=0.0005))
    budget.charge("m", _usage(0, 50))
    assert budget.exhausted() == "run cost budget exhausted"


def test_a_resumed_run_keeps_its_spending() -> None:
    budget = RunBudget(HarnessConfig(max_run_tokens=100), tokens=100)
    assert budget.exhausted() == "run token budget exhausted"
    assert budget.take_unbilled() == (0, 0.0)


def test_unpriced_models_cannot_run_under_a_cost_limit() -> None:
    with pytest.raises(ValidationError, match="a cost limit needs model_prices"):
        HarnessConfig(max_run_cost_usd=1)
    with pytest.raises(HarnessFault, match="no price"):
        RunBudget(_priced(max_run_cost_usd=1)).charge("other", _usage(1, 1))


def test_tenant_limit_counts_what_others_spent() -> None:
    budget = RunBudget(HarnessConfig(tenant_daily_tokens=100))
    budget.charge("m", _usage(20, 0))
    assert budget.take_unbilled() == (20, 0.0)
    budget.limit_tenant(tokens_used=70, cost_used=0)
    budget.charge("m", _usage(29, 0))
    assert budget.exhausted() is None
    budget.charge("m", _usage(1, 0))
    assert budget.exhausted() == "the tenant's daily quota is exhausted"
    assert budget.take_unbilled() == (30, 0.0)


async def test_model_calls_are_metered_live_and_stop_when_the_budget_is_gone() -> None:
    seen: list[Usage] = []
    budget = RunBudget(HarnessConfig(max_run_tokens=15))
    model = ScriptedLlm(text("first"), text("never sent"))
    agent = LlmAgent(name="agent", model=model)

    with metered(RoleMeter(budget, seen.append)):
        first = await run_isolated(agent, "go", max_llm_calls=1)
        second = await run_isolated(agent, "go", max_llm_calls=1)
    outside = await run_isolated(agent, "go", max_llm_calls=1)

    assert first.text == "first" and budget.tokens == 15
    assert second.error == "run token budget exhausted" and second.tokens == 0
    assert outside.text == "never sent" and budget.tokens == 15
    assert [(item.model, item.tokens) for item in seen] == [("scripted", 15)]
    assert seen[0].seconds >= 0


@pytest.mark.parametrize("limit", ["attempt", "run"])
async def test_worker_gets_one_closing_turn_when_tokens_run_out(limit: str) -> None:
    offered: list[list[str]] = []

    async def lookup() -> str:
        """Look something up."""
        return "data"

    async def finish_task() -> str:
        """Finish."""
        return "done"

    def record(request: object) -> object:
        tools = request.config.tools or []  # type: ignore[attr-defined]
        offered.append([d.name for tool in tools for d in tool.function_declarations])
        return call(("lookup", {}))

    config = HarnessConfig(max_attempt_tokens=30 if limit == "attempt" else 1000)
    spent = iter([None, None, "run token budget exhausted", "unused"])
    guard = AttemptGuard(
        config, run_exhausted=(lambda: None) if limit == "attempt" else (lambda: next(spent))
    )
    agent = LlmAgent(
        name="worker",
        model=ScriptedLlm(record, record, record),  # type: ignore[arg-type]
        tools=[lookup, finish_task],
        before_model_callback=guard.before_model,
        after_model_callback=guard.after_model,
    )

    await run_isolated(agent, "go", max_llm_calls=6)

    assert offered == [["lookup", "finish_task"]] * 2 + [["finish_task"]]
    assert guard.outcome is not None
    assert guard.outcome.status == OutcomeStatus.BUDGET_EXHAUSTED
    assert guard.outcome.detail == f"{limit} token budget exhausted"
    assert guard.tokens == 45
