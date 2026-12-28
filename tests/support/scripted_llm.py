"""Deterministic model double. No network, no API key.

Each script entry is one model turn: an ``LlmResponse``, an ``Exception`` to
raise, or a callable ``(LlmRequest) -> LlmResponse``. Running past the end of the
script fails loudly, so a loop that should have stopped cannot pass silently.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from typing import Any

from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.genai import types
from pydantic import PrivateAttr

Turn = LlmResponse | Exception | Callable[[LlmRequest], LlmResponse]


def text(value: str) -> LlmResponse:
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text=value)]),
        usage_metadata=_usage(),
    )


def call(*calls: tuple[str, dict[str, Any]]) -> LlmResponse:
    """One model turn that requests one or more tool calls in parallel."""
    parts = [
        types.Part(function_call=types.FunctionCall(name=name, args=args)) for name, args in calls
    ]
    return LlmResponse(content=types.Content(role="model", parts=parts), usage_metadata=_usage())


def _usage() -> types.GenerateContentResponseUsageMetadata:
    return types.GenerateContentResponseUsageMetadata(
        prompt_token_count=10, candidates_token_count=5, total_token_count=15
    )


class ScriptedLlm(BaseLlm):
    model: str = "scripted"
    _turns: list[Turn] = PrivateAttr(default_factory=list)
    _requests: list[LlmRequest] = PrivateAttr(default_factory=list)

    def __init__(self, *turns: Turn) -> None:
        super().__init__(model="scripted")
        self._turns = list(turns)

    @property
    def requests(self) -> list[LlmRequest]:
        """Every request the model actually received, in order."""
        return self._requests

    def seen_text(self) -> str:
        """All request contents, serialised. Use it for leak assertions."""
        return "\n".join(
            content.model_dump_json(exclude_none=True)
            for request in self._requests
            for content in request.contents
        )

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self._requests.append(
            llm_request.model_copy(update={"contents": list(llm_request.contents)})
        )
        if not self._turns:
            raise AssertionError("ScriptedLlm: the agent asked for more turns than scripted")
        turn = self._turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        yield turn if isinstance(turn, LlmResponse) else turn(llm_request)
