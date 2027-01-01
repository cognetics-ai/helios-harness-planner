"""Track and enforce the budgets for one worker attempt."""

from collections import Counter
from collections.abc import Callable

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from helios.config import HarnessConfig
from helios.contracts import ArtifactRef, Decision, OutcomeStatus, ToolCallRecord, WorkerOutcome

_EXIT_TOOLS = frozenset({"finish_task", "report_blocked"})
_CLOSING_NOTICE = "Budget used. Call finish_task or report_blocked now."


class AttemptGuard:
    def __init__(
        self,
        config: HarnessConfig,
        *,
        tainted: bool = False,
        run_exhausted: Callable[[], str | None] = lambda: None,
    ) -> None:
        self._config = config
        self._outcome: WorkerOutcome | None = None
        self._identical_calls: Counter[tuple[str, str]] = Counter()
        self.tainted = tainted
        self.ledger: list[ToolCallRecord] = []
        self.artifacts: dict[str, ArtifactRef] = {}
        self.decisions: dict[str, Decision] = {}
        self.turns = 0
        self.tokens = 0
        self._run_exhausted = run_exhausted
        self._stop_reason: str | None = None
        self.tool_calls = 0
        self.calls_in_turn = 0

    @property
    def closing(self) -> bool:
        return self.turns > self._config.max_iterations or self._stop_reason is not None

    def _spent(self) -> str | None:
        if self.tokens >= self._config.max_attempt_tokens:
            return "attempt token budget exhausted"
        return self._run_exhausted()

    @property
    def outcome(self) -> WorkerOutcome | None:
        return self._outcome

    def finish(self, outcome: WorkerOutcome) -> None:
        if self._outcome is None:
            self._outcome = outcome

    def before_model(
        self, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> LlmResponse | None:
        if self._outcome is None:
            if not self.closing:
                # Out of tokens: this turn becomes the closing turn, so that the work is reported.
                self._stop_reason = self._spent()
                exhausted = self._stop_reason is not None and self.turns == 0
            else:
                exhausted = True
            if exhausted:
                self.finish(
                    WorkerOutcome(
                        status=OutcomeStatus.BUDGET_EXHAUSTED,
                        turns=self.turns,
                        detail=self._stop_reason or "",
                    )
                )
        if self._outcome is not None:
            return LlmResponse(
                content=types.Content(role="model", parts=[types.Part(text="[halted by harness]")])
            )

        self.turns += 1
        self.calls_in_turn = 0
        if self.closing:
            declarations = [
                declaration
                for tool in llm_request.config.tools or ()
                if isinstance(tool, types.Tool)
                for declaration in tool.function_declarations or ()
                if declaration.name in _EXIT_TOOLS
            ]
            llm_request.config.tools = (
                [types.Tool(function_declarations=declarations)] if declarations else []
            )
            llm_request.append_instructions([_CLOSING_NOTICE])
        return None

    def after_model(self, callback_context: CallbackContext, llm_response: LlmResponse) -> None:
        if llm_response.usage_metadata is not None:
            self.tokens += llm_response.usage_metadata.total_token_count or 0
        if not llm_response.partial:
            parts = llm_response.content.parts if llm_response.content is not None else None
            self.calls_in_turn = sum(part.function_call is not None for part in parts or ())

    def admit(self, tool: str, args_sha256: str) -> str | None:
        """Count a domain tool request and return the reason it was denied, if any."""
        self.tool_calls += 1
        key = (tool, args_sha256)
        self._identical_calls[key] += 1

        if self._outcome is not None:
            return "attempt has ended"
        if self.closing:
            return "domain tools are unavailable on the closing turn"
        if self.tool_calls > self._config.max_tool_calls:
            return "tool call budget exhausted"
        if self._identical_calls[key] > self._config.max_identical_calls:
            return "identical tool call limit exceeded"
        return None
