"""Count a run's tokens and dollars as they are spent, across all of its parallel attempts."""

from collections.abc import Callable
from dataclasses import dataclass

from google.genai import types

from helios.config import HarnessConfig
from helios.errors import HarnessFault


@dataclass(frozen=True)
class Usage:
    model: str
    tokens: int
    cost_usd: float
    seconds: float


class RunBudget:
    """One per invocation. Every model call in the run reports here before the next one starts.

    It lives on one event loop and never awaits while it changes, so it needs no lock.
    """

    def __init__(self, config: HarnessConfig, *, tokens: int = 0, cost_usd: float = 0.0) -> None:
        self._config = config
        self.tokens = tokens
        self.cost_usd = cost_usd
        self._billed = (tokens, cost_usd)
        self._tenant_tokens: float | None = None
        self._tenant_cost: float | None = None

    def charge(self, model: str, usage: types.GenerateContentResponseUsageMetadata) -> float:
        total = usage.total_token_count or 0
        prompt = usage.prompt_token_count or 0
        price = self._config.model_prices.get(model)
        if price is None:
            if self._config.max_run_cost_usd is not None and total:
                raise HarnessFault(f"model {model!r} has no price, so its cost cannot be limited")
            cost = 0.0
        else:
            # Everything that is not prompt is billed as output. Thinking tokens are output.
            output = max(total - prompt, usage.candidates_token_count or 0)
            cost = (prompt * price.input + output * price.output) / 1_000_000
        self.tokens += total
        self.cost_usd += cost
        return cost

    def take_unbilled(self) -> tuple[int, float]:
        """Return what was spent since the last call, for a shared tenant counter."""
        tokens, cost = self.tokens - self._billed[0], self.cost_usd - self._billed[1]
        self._billed = (self.tokens, self.cost_usd)
        return tokens, cost

    def limit_tenant(self, *, tokens_used: int, cost_used: float) -> None:
        """Apply what the tenant has left today to the rest of this run."""
        config = self._config
        if config.tenant_daily_tokens is not None:
            self._tenant_tokens = self.tokens + config.tenant_daily_tokens - tokens_used
        if config.tenant_daily_cost_usd is not None:
            self._tenant_cost = self.cost_usd + config.tenant_daily_cost_usd - cost_used

    def exhausted(self) -> str | None:
        config = self._config
        if self.tokens >= config.max_run_tokens:
            return "run token budget exhausted"
        if config.max_run_cost_usd is not None and self.cost_usd >= config.max_run_cost_usd:
            return "run cost budget exhausted"
        if (self._tenant_tokens is not None and self.tokens >= self._tenant_tokens) or (
            self._tenant_cost is not None and self.cost_usd >= self._tenant_cost
        ):
            return "the tenant's daily quota is exhausted"
        return None


class RoleMeter:
    """Charge one role's model calls to the run."""

    def __init__(self, budget: RunBudget, on_usage: Callable[[Usage], None]) -> None:
        self._budget = budget
        self._on_usage = on_usage

    def exhausted(self) -> str | None:
        return self._budget.exhausted()

    def record(
        self, model: str, usage: types.GenerateContentResponseUsageMetadata, seconds: float
    ) -> None:
        cost = self._budget.charge(model, usage)
        self._on_usage(Usage(model, usage.total_token_count or 0, cost, seconds))
