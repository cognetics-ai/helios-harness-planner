"""Validate structured model replies and request bounded repairs."""

from collections.abc import Callable
from typing import TypeVar

from google.adk.agents import LlmAgent
from google.adk.models import BaseLlm
from pydantic import BaseModel, ValidationError

from helios.errors import RecoverableFault
from helios.rendering import block
from helios.runtime import run_isolated

T = TypeVar("T", bound=BaseModel)


class RoleFailed(RecoverableFault):
    def __init__(self, message: str, *, tokens: int) -> None:
        self.tokens = tokens
        super().__init__(message)


def _schema_feedback(error: ValidationError) -> str:
    lines = []
    for issue in error.errors(include_input=False, include_context=False, include_url=False):
        location = ".".join(map(str, issue["loc"])) or "reply"
        lines.append(f"{location}: {issue['msg']}")
    return "\n".join(lines)


async def structured_call(
    *,
    name: str,
    model: BaseLlm,
    instruction: str,
    schema: type[T],
    message: str,
    check: Callable[[T], None],
    max_repairs: int,
) -> tuple[T, int]:
    if max_repairs < 0:
        raise ValueError("max_repairs must be non-negative")

    agent = LlmAgent(
        name=name, model=model, instruction=lambda _ctx: instruction, output_schema=schema
    )
    tokens = 0
    feedback = ""

    for attempt in range(max_repairs + 1):
        request = message
        if attempt:
            request = (
                f"{message}\n\nCorrect the validation errors and return a new JSON reply.\n"
                f"{block('validation_error', feedback)}"
            )

        result = await run_isolated(agent, request, max_llm_calls=1)
        tokens += result.tokens
        if result.error is not None:
            raise RoleFailed(f"{name}: {result.error}", tokens=tokens)

        try:
            value = schema.model_validate_json(result.text)
            check(value)
        except ValidationError as exc:
            feedback = _schema_feedback(exc)[:2000]
        except ValueError as exc:
            feedback = str(exc)[:2000]
        else:
            return value, tokens

    raise RoleFailed(f"{name}: {feedback}", tokens=tokens)
