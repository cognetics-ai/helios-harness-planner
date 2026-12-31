"""Typed application interface for Helios runs and commands."""

from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

from google.adk.apps.app import App
from google.adk.artifacts.base_artifact_service import BaseArtifactService
from google.adk.errors import StaleSessionError
from google.adk.errors.already_exists_error import AlreadyExistsError
from google.adk.runners import Runner
from google.adk.sessions.base_session_service import BaseSessionService
from google.genai import types

from helios.contracts import Command, Record, RunState
from helios.orchestrator import COMMAND_KEY, RUN_KEY


class HarnessEvent(Record):
    type: str
    run_id: str | None
    status: str | None
    text: str | None
    data: dict[str, Any]


class SessionBusy(RuntimeError):
    """Another writer changed the session during the invocation."""


class HarnessService:
    def __init__(
        self,
        app: App,
        *,
        session_service: BaseSessionService,
        artifact_service: BaseArtifactService,
    ) -> None:
        self._app = app
        self._sessions = session_service
        self._artifacts = artifact_service

    def start(
        self, *, user_id: str, session_id: str, goal: str
    ) -> AsyncGenerator[HarnessEvent, None]:
        return self._stream(user_id, session_id, Command(kind="start"), goal)

    def resume(self, *, user_id: str, session_id: str) -> AsyncGenerator[HarnessEvent, None]:
        return self._stream(user_id, session_id, Command(kind="resume"))

    def approve(
        self, *, user_id: str, session_id: str, action_id: str, actor: str
    ) -> AsyncGenerator[HarnessEvent, None]:
        return self._stream(
            user_id, session_id, Command(kind="approve", action_id=action_id, actor=actor)
        )

    def deny(
        self, *, user_id: str, session_id: str, action_id: str, actor: str
    ) -> AsyncGenerator[HarnessEvent, None]:
        return self._stream(
            user_id, session_id, Command(kind="deny", action_id=action_id, actor=actor)
        )

    def cancel(self, *, user_id: str, session_id: str) -> AsyncGenerator[HarnessEvent, None]:
        return self._stream(user_id, session_id, Command(kind="cancel"))

    async def state(self, *, user_id: str, session_id: str) -> RunState | None:
        session = await self._sessions.get_session(
            app_name=self._app.name, user_id=user_id, session_id=session_id
        )
        raw = session.state.get(RUN_KEY) if session is not None else None
        return RunState.model_validate(raw) if raw is not None else None

    async def _stream(
        self, user_id: str, session_id: str, command: Command, message: str | None = None
    ) -> AsyncGenerator[HarnessEvent, None]:
        content = types.Content(
            role="user",
            parts=[types.Part(text=message if message is not None else f"/{command.kind}")],
        )
        try:
            async with Runner(
                app=self._app,
                session_service=self._sessions,
                artifact_service=self._artifacts,
                auto_create_session=True,
            ) as runner:
                async with aclosing(
                    runner.run_async(
                        user_id=user_id,
                        session_id=session_id,
                        new_message=content,
                        state_delta={COMMAND_KEY: command.model_dump(mode="json")},
                    )
                ) as events:
                    async for event in events:
                        metadata = (event.custom_metadata or {}).get("helios")
                        if not isinstance(metadata, dict) or "type" not in metadata:
                            continue
                        parts = event.content.parts if event.content is not None else None
                        text = [
                            part.text
                            for part in parts or ()
                            if part.text is not None and not part.thought
                        ]
                        yield HarnessEvent(
                            type=metadata["type"],
                            run_id=metadata.get("run_id"),
                            status=metadata.get("status"),
                            text="".join(text) if text else None,
                            data={
                                key: value
                                for key, value in metadata.items()
                                if key not in {"type", "run_id", "status"}
                            },
                        )
        except (StaleSessionError, AlreadyExistsError) as exc:
            raise SessionBusy(f"session {session_id!r} was updated by another writer") from exc
