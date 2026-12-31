from collections.abc import Callable

import pytest

from helios.contracts import PlanDraft
from helios.planning import validate_plan
from helios.rendering import block
from helios.structured import RoleFailed, structured_call
from tests.support.scripted_llm import ScriptedLlm, text

_MESSAGE = "Make a plan for the requested report."
_VALID = PlanDraft(direct_answer="The report is ready.", assumptions=[], milestones=[])


def _check(plan: PlanDraft) -> None:
    validate_plan(plan, tools=set(), max_milestones=3)


async def _call(
    model: ScriptedLlm,
    *,
    check: Callable[[PlanDraft], None] = _check,
    instruction: str = "Return a plan in the requested schema.",
    max_repairs: int = 1,
) -> tuple[PlanDraft, int]:
    return await structured_call(
        name="planner",
        model=model,
        instruction=instruction,
        schema=PlanDraft,
        message=_MESSAGE,
        check=check,
        max_repairs=max_repairs,
    )


def _request_text(model: ScriptedLlm, index: int) -> str:
    return "\n".join(
        part.text
        for content in model.requests[index].contents
        for part in content.parts or ()
        if part.text is not None
    )


async def test_valid_reply_returns_value_and_tokens() -> None:
    model = ScriptedLlm(text(_VALID.model_dump_json()))

    value, tokens = await _call(model)

    assert value == _VALID
    assert tokens == 15
    assert len(model.requests) == 1
    assert _request_text(model, 0) == _MESSAGE
    assert model.requests[0].config.response_schema is PlanDraft


@pytest.mark.parametrize(
    ("bad_reply", "error"),
    [
        ("discard-this-bad-reply", "Invalid JSON"),
        (
            '{"direct_answer":{"value":"discard-this-bad-reply"},"assumptions":[],"milestones":[]}',
            "Input should be a valid string",
        ),
    ],
    ids=["malformed-json", "invalid-field"],
)
async def test_schema_error_is_repaired(bad_reply: str, error: str) -> None:
    model = ScriptedLlm(text(bad_reply), text(_VALID.model_dump_json()))

    value, tokens = await _call(model)

    assert value == _VALID
    assert tokens == 30
    assert len(model.requests) == 2
    repair = _request_text(model, 1)
    assert _MESSAGE in repair
    assert error in repair
    assert "discard-this-bad-reply" not in repair


async def test_check_error_is_repaired() -> None:
    bad_plan = PlanDraft(direct_answer=None, assumptions=["discard-this-plan"], milestones=[])
    model = ScriptedLlm(text(bad_plan.model_dump_json()), text(_VALID.model_dump_json()))

    value, tokens = await _call(model)

    assert value == _VALID
    assert tokens == 30
    assert len(model.requests) == 2
    repair = _request_text(model, 1)
    assert "at least one milestone" in repair
    assert "discard-this-plan" not in repair


@pytest.mark.parametrize("max_repairs", [0, 2])
async def test_gives_up_after_max_repairs(max_repairs: int) -> None:
    count = max_repairs + 1
    model = ScriptedLlm(*(text(_VALID.model_dump_json()) for _ in range(count)))
    reason = "Missing evidence. " + "x" * 2000 + " This tail exceeds the repair limit."

    def reject(plan: PlanDraft) -> None:
        raise ValueError(reason)

    with pytest.raises(RoleFailed, match="Missing evidence") as exc_info:
        await _call(model, max_repairs=max_repairs, check=reject)

    assert exc_info.value.tokens == 15 * count
    assert len(model.requests) == count
    for index in range(1, count):
        repair = _request_text(model, index)
        assert repair.count(_MESSAGE) == 1
        assert repair.count("Missing evidence.") == 1
        assert reason[:2000] in repair
        assert reason[:2001] not in repair


async def test_instruction_braces_are_literal() -> None:
    instruction = "Use {x} literally in the explanation."
    model = ScriptedLlm(text(_VALID.model_dump_json()))

    value, _ = await _call(model, instruction=instruction)

    assert value == _VALID
    assert instruction in str(model.requests[0].config.system_instruction)


async def test_agent_has_no_tools() -> None:
    model = ScriptedLlm(text(_VALID.model_dump_json()))

    await _call(model)

    request = model.requests[0]
    assert not request.config.tools
    assert not request.tools_dict


def test_block_renders_strings_and_json() -> None:
    assert block("a", "x") == "<a>\nx\n</a>"
    assert block("a", {"b": 1}) == '<a>\n{"b": 1}\n</a>'
