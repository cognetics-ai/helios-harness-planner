"""ADK contract tests: the framework behaviours SPEC.md section 5 relies on.

These test Google ADK, not this project. They run before any harness code exists.
If an ADK upgrade turns one red, fix the design against SPEC.md first. Do not edit
the assertion to make it pass.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from typing import Any, Literal

import pytest
from google.adk.agents import BaseAgent, LlmAgent, RunConfig
from google.adk.agents.invocation_context import InvocationContext, LlmCallsLimitExceededError
from google.adk.apps import App
from google.adk.events import Event, EventActions
from google.adk.models import LlmRequest, LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool, ToolContext
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tests.support.scripted_llm import ScriptedLlm, call, text

APP, USER = "helios_contract", "u1"


def user(message: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part(text=message)])


async def drive(
    agent: BaseAgent,
    *,
    message: str = "go",
    run_config: RunConfig | None = None,
    service: Any = None,
    session_id: str = "s1",
) -> list[Event]:
    service = service or InMemorySessionService()
    if await service.get_session(app_name=APP, user_id=USER, session_id=session_id) is None:
        await service.create_session(app_name=APP, user_id=USER, session_id=session_id)
    runner = Runner(app=App(name=APP, root_agent=agent), session_service=service)
    return [
        event
        async for event in runner.run_async(
            user_id=USER, session_id=session_id, new_message=user(message), run_config=run_config
        )
    ]


def search(query: str) -> dict[str, Any]:
    """Search."""
    return {"status": "ok", "data": f"RAW-OBSERVATION {query}"}


def finish_task(summary: str, artifacts: list[str], tool_context: ToolContext) -> dict[str, Any]:
    """Finish."""
    if not summary.strip():
        return {"status": "rejected", "error": "summary is empty"}
    tool_context.actions.skip_summarization = True
    return {"status": "accepted"}


# --- C1..C3: worker exit -----------------------------------------------------


async def test_c1_skip_summarization_ends_the_react_loop() -> None:
    llm = ScriptedLlm(
        call(("search", {"query": "a"})),
        call(("finish_task", {"summary": "done", "artifacts": []})),
    )
    events = await drive(LlmAgent(name="w", model=llm, tools=[search, finish_task]))
    assert len(llm.requests) == 2  # no third "summarise the tool result" turn
    assert events[-1].is_final_response()


async def test_c2_a_rejected_finish_keeps_the_loop_alive() -> None:
    llm = ScriptedLlm(
        call(("finish_task", {"summary": " ", "artifacts": []})),
        call(("finish_task", {"summary": "done", "artifacts": []})),
    )
    await drive(LlmAgent(name="w", model=llm, tools=[finish_task]))
    assert len(llm.requests) == 2


async def test_c3_finish_beside_other_calls_still_runs_those_calls() -> None:
    """ADK does not serialise a turn. The harness must reject a non-solo finish."""
    ran: list[str] = []

    def write(value: str) -> dict[str, str]:
        """Write."""
        ran.append(value)
        return {"status": "ok"}

    llm = ScriptedLlm(
        call(("write", {"value": "x"}), ("finish_task", {"summary": "done", "artifacts": []}))
    )
    await drive(LlmAgent(name="w", model=llm, tools=[write, finish_task]))
    assert ran == ["x"]
    assert len(llm.requests) == 1


# --- C4..C7: budgets ---------------------------------------------------------


async def test_c4_before_tool_callback_can_block_a_call() -> None:
    ran: list[str] = []

    def danger(value: str) -> dict[str, str]:
        """Danger."""
        ran.append(value)
        return {"status": "ok"}

    def deny(tool: Any, args: dict[str, Any], tool_context: ToolContext) -> dict[str, Any]:
        return {"status": "denied"}

    llm = ScriptedLlm(call(("danger", {"value": "x"})), text("stopped"))
    await drive(LlmAgent(name="w", model=llm, tools=[danger], before_tool_callback=deny))
    assert ran == []
    assert "denied" in llm.seen_text()


async def test_c5_before_model_callback_can_end_the_loop_without_a_model_call() -> None:
    def stop(callback_context: Any, llm_request: LlmRequest) -> LlmResponse:
        return LlmResponse(content=types.Content(role="model", parts=[types.Part(text="halt")]))

    llm = ScriptedLlm()
    events = await drive(LlmAgent(name="w", model=llm, before_model_callback=stop))
    assert llm.requests == []
    assert events[-1].is_final_response()


async def test_c6_before_model_callback_can_narrow_the_declared_tools() -> None:
    def only_finish(callback_context: Any, llm_request: LlmRequest) -> None:
        for tool in llm_request.config.tools or []:
            tool.function_declarations = [
                d for d in tool.function_declarations or [] if d.name == "finish_task"
            ]

    llm = ScriptedLlm(call(("finish_task", {"summary": "done", "artifacts": []})))
    await drive(
        LlmAgent(
            name="w", model=llm, tools=[search, finish_task], before_model_callback=only_finish
        )
    )
    declared = [
        d.name for t in llm.requests[0].config.tools or [] for d in t.function_declarations or []
    ]
    assert declared == ["finish_task"]


async def test_c7_run_config_max_llm_calls_is_a_hard_backstop() -> None:
    llm = ScriptedLlm(*[call(("search", {"query": str(i)})) for i in range(10)])
    with pytest.raises(LlmCallsLimitExceededError):
        await drive(
            LlmAgent(name="w", model=llm, tools=[search]), run_config=RunConfig(max_llm_calls=3)
        )
    assert len(llm.requests) == 3


# --- C8..C11: isolation and state --------------------------------------------


class Isolating(BaseAgent):
    """Runs each worker in a throwaway Runner and commits only a summary."""

    workers: list[LlmAgent] = Field(default_factory=list)

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        for index, worker in enumerate(self.workers):
            memory = ctx.session.state.get("harness:memory", {})
            await drive(worker, message=f"milestone {index}; memory={memory}")
            yield Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                actions=EventActions(
                    state_delta={"harness:memory": {**memory, f"m{index}": "SUMMARY"}}
                ),
            )
            assert f"m{index}" in ctx.session.state["harness:memory"]  # visible after the yield


def _worker(name: str) -> tuple[LlmAgent, ScriptedLlm]:
    llm = ScriptedLlm(
        call(("search", {"query": name})), call(("finish_task", {"summary": "s", "artifacts": []}))
    )
    return LlmAgent(name=name, model=llm, tools=[search, finish_task]), llm


async def test_c8_a_nested_runner_isolates_raw_observations() -> None:
    (w1, llm1), (w2, llm2) = _worker("one"), _worker("two")
    service = InMemorySessionService()
    await drive(Isolating(name="outer", workers=[w1, w2]), service=service)
    session = await service.get_session(app_name=APP, user_id=USER, session_id="s1")
    assert session is not None
    assert session.state["harness:memory"] == {"m0": "SUMMARY", "m1": "SUMMARY"}
    assert "RAW-OBSERVATION" not in "".join(e.model_dump_json() for e in session.events)
    assert "RAW-OBSERVATION one" in llm1.seen_text()
    assert "RAW-OBSERVATION one" not in llm2.seen_text()
    assert "SUMMARY" in llm2.seen_text()


async def test_c9_sharing_a_session_leaks_observations() -> None:
    """Why C8 exists: sub-agents on one session do see each other's tool results."""
    (w1, _), (w2, llm2) = _worker("one"), _worker("two")

    class Shared(BaseAgent):
        async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
            for worker in self.sub_agents:
                async for event in worker.run_async(ctx):
                    yield event

    await drive(Shared(name="outer", sub_agents=[w1, w2]))
    assert "RAW-OBSERVATION one" in llm2.seen_text()


async def test_c10_state_changes_need_an_event_to_persist() -> None:
    class Mutates(BaseAgent):
        async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
            ctx.session.state["harness:lost"] = 1
            yield Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                actions=EventActions(state_delta={"harness:kept": 1}),
            )

    service = InMemorySessionService()
    await drive(Mutates(name="outer"), service=service)
    session = await service.get_session(app_name=APP, user_id=USER, session_id="s1")
    assert session is not None
    assert session.state.get("harness:kept") == 1
    assert "harness:lost" not in session.state


async def test_c11_database_sessions_persist_and_reject_stale_writers(tmp_path: Any) -> None:
    from google.adk.sessions import DatabaseSessionService

    url = f"sqlite+aiosqlite:///{tmp_path}/s.db"
    first = DatabaseSessionService(db_url=url)
    await first.create_session(app_name=APP, user_id=USER, session_id="s1")

    def commit(value: int) -> Event:
        return Event(author="a", actions=EventActions(state_delta={"harness:n": value}))

    a = await first.get_session(app_name=APP, user_id=USER, session_id="s1")
    b = await first.get_session(app_name=APP, user_id=USER, session_id="s1")
    assert a is not None and b is not None
    await first.append_event(a, commit(1))
    with pytest.raises(Exception, match=r"(?i)stale|modified|updated"):
        await first.append_event(b, commit(2))

    second = DatabaseSessionService(db_url=url)  # a new process after a crash
    restored = await second.get_session(app_name=APP, user_id=USER, session_id="s1")
    assert restored is not None and restored.state["harness:n"] == 1


# --- C12..C14: structured output ---------------------------------------------


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    kind: Literal["a", "b"]
    note: str | None
    depends_on: list[str]


class Doc(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[Item]


async def test_c12_output_schema_is_validated_into_state() -> None:
    llm = ScriptedLlm(text('{"items":[{"id":"m1","kind":"a","note":null,"depends_on":[]}]}'))
    events = await drive(LlmAgent(name="p", model=llm, output_schema=Doc, output_key="out"))
    assert events[-1].actions.state_delta["out"]["items"][0]["id"] == "m1"


async def test_c13_invalid_structured_output_raises() -> None:
    """ADK does not repair bad JSON. The harness owns the bounded repair retry."""
    llm = ScriptedLlm(text('{"items":[{"id":"m1","kind":"zzz"}]}'))
    with pytest.raises(ValidationError):
        await drive(LlmAgent(name="p", model=llm, output_schema=Doc, output_key="out"))


def test_c14_litellm_sends_a_strict_openai_schema() -> None:
    from google.adk.models import lite_llm

    payload = lite_llm._to_litellm_response_format(Doc, "openai/gpt-6.2-sol")
    assert payload is not None
    assert payload["json_schema"]["strict"] is True
    schema = payload["json_schema"]["schema"]
    for obj in (schema, *schema["$defs"].values()):
        assert obj["additionalProperties"] is False
        assert set(obj["required"]) == set(obj["properties"])


# --- C15..C17: concurrency, usage, errors ------------------------------------


async def test_c15_nested_runners_can_run_concurrently() -> None:
    pairs = [_worker(f"w{i}") for i in range(4)]
    await asyncio.gather(*(drive(worker) for worker, _ in pairs))
    for i, (_, llm) in enumerate(pairs):
        seen = llm.seen_text()
        assert f"RAW-OBSERVATION w{i}" in seen
        assert not any(f"RAW-OBSERVATION w{j}" in seen for j in range(4) if j != i)


async def test_c16_events_carry_token_usage() -> None:
    llm = ScriptedLlm(call(("search", {"query": "a"})), text("done"))
    events = await drive(LlmAgent(name="w", model=llm, tools=[search]))
    assert sum(e.usage_metadata.total_token_count or 0 for e in events if e.usage_metadata) == 30


async def test_c17_tool_exceptions_escape_unless_handled() -> None:
    def broken() -> dict[str, str]:
        """Broken."""
        raise RuntimeError("upstream 503")

    with pytest.raises(RuntimeError):
        await drive(LlmAgent(name="w", model=ScriptedLlm(call(("broken", {}))), tools=[broken]))

    def to_observation(
        tool: Any, args: dict[str, Any], tool_context: ToolContext, error: Exception
    ) -> dict[str, Any]:
        return {"status": "error", "error": str(error)}

    llm = ScriptedLlm(call(("broken", {})), text("recovered"))
    await drive(
        LlmAgent(name="w", model=llm, tools=[broken], on_tool_error_callback=to_observation)
    )
    assert "upstream 503" in llm.seen_text()


async def test_c18_function_tool_signature_hides_tool_context() -> None:
    declaration = FunctionTool(finish_task)._get_declaration()
    assert declaration is not None
    dumped = declaration.model_dump_json(exclude_none=True)
    assert "summary" in dumped and "artifacts" in dumped
    assert "tool_context" not in dumped


# --- C19..C21: provider payload, templating, undeclared tools ----------------


async def test_c19_litellm_forwards_required_tool_choice() -> None:
    """The worker sets mode=ANY so a text-only turn cannot end its loop silently."""
    from google.adk.models.lite_llm import LiteLlm, LiteLLMClient
    from litellm import ModelResponse

    sent: dict[str, Any] = {}

    class Capture(LiteLLMClient):
        async def acompletion(self, model: Any, messages: Any, tools: Any, **kwargs: Any) -> Any:
            sent.update(kwargs, model=model, tools=tools)
            return ModelResponse(
                choices=[
                    {"message": {"role": "assistant", "content": "x"}, "finish_reason": "stop"}
                ]
            )

    llm = LiteLlm(model="openai/gpt-6-luna", llm_client=Capture(), num_retries=2, timeout=60)
    agent = LlmAgent(
        name="w",
        model=llm,
        tools=[search],
        generate_content_config=types.GenerateContentConfig(
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.ANY
                )
            )
        ),
    )
    await drive(agent)
    assert sent["tool_choice"] == "required"
    assert (sent["num_retries"], sent["timeout"]) == (2, 60)


async def test_c20_string_instructions_are_templated_but_providers_are_not() -> None:
    """A brace in a string instruction is read as a state key. Use an InstructionProvider."""
    with pytest.raises(KeyError):
        await drive(LlmAgent(name="w", model=ScriptedLlm(text("x")), instruction="Use {missing}"))
    llm = ScriptedLlm(text("x"))
    await drive(LlmAgent(name="w", model=llm, instruction=lambda _ctx: "Use {missing}"))
    assert "{missing}" in str(llm.requests[0].config.system_instruction)


async def test_c21_an_undeclared_tool_call_never_runs() -> None:
    llm = ScriptedLlm(call(("not_granted", {})), text("x"))
    await drive(LlmAgent(name="w", model=llm, tools=[search]))
    assert "no tool with that name" in llm.seen_text()
