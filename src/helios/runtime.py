"""Run an agent in a session that lasts for one invocation."""

from contextlib import aclosing
from dataclasses import dataclass

from google.adk.agents import LlmAgent, RunConfig
from google.adk.apps import App
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types


@dataclass(frozen=True)
class IsolatedResult:
    text: str
    tokens: int
    error: str | None


async def run_isolated(agent: LlmAgent, message: str, *, max_llm_calls: int) -> IsolatedResult:
    app_name = "helios_isolated"
    user_id = "isolated"
    final_text = ""
    tokens = 0
    error: str | None = None

    try:
        service = InMemorySessionService()
        app = App(name=app_name, root_agent=agent)
        async with Runner(app=app, session_service=service) as runner:
            session = await service.create_session(app_name=app_name, user_id=user_id)
            try:
                events = runner.run_async(
                    user_id=user_id,
                    session_id=session.id,
                    new_message=types.Content(role="user", parts=[types.Part(text=message)]),
                    run_config=RunConfig(max_llm_calls=max_llm_calls),
                )
                async with aclosing(events) as stream:
                    async for event in stream:
                        if event.usage_metadata is not None:
                            tokens += event.usage_metadata.total_token_count or 0
                        if event.error_code:
                            error = event.error_code
                            if event.error_message:
                                error = f"{error}: {event.error_message}"
                            break
                        if not event.partial and event.content is not None:
                            text = "".join(
                                part.text
                                for part in event.content.parts or ()
                                if part.text is not None and not part.thought
                            )
                            if text:
                                final_text = text
            finally:
                await service.delete_session(
                    app_name=app_name, user_id=user_id, session_id=session.id
                )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    return IsolatedResult(text=final_text, tokens=tokens, error=error)
