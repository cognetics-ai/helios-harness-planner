"""Typed application interface for Helios runs and commands."""

import time
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any, Protocol

from google.adk.apps.app import App
from google.adk.artifacts.base_artifact_service import BaseArtifactService
from google.adk.errors import StaleSessionError
from google.adk.errors.already_exists_error import AlreadyExistsError
from google.adk.runners import Runner
from google.adk.sessions.base_session_service import BaseSessionService, GetSessionConfig
from google.adk.sessions.session import Session
from google.genai import types

from helios.audit import AuditEntry, AuditSink
from helios.contracts import Actor, Command, Record, RunState
from helios.leases import LEASE_KEY, is_live, read_lease
from helios.orchestrator import COMMAND_KEY, RUN_KEY
from helios.redaction import redact
from helios.stores import CancelSignals, RunIndex, RunRef
from helios.tools.execution import args_sha256


class HarnessEvent(Record):
    type: str
    run_id: str | None
    status: str | None
    text: str | None
    data: dict[str, Any]


class SessionBusy(RuntimeError):
    """Another process is driving this session, or changed it during the invocation."""


class Authenticator(Protocol):
    async def __call__(self, credential: str) -> Actor:
        """Verify a credential, such as a bearer token. Raise ``PermissionError`` if it is bad."""
        ...


def audit_entries(event: HarnessEvent) -> list[tuple[str, dict[str, Any]]]:
    """Map a committed event to audit records. Arguments appear as hashes, goals not at all."""
    data = event.data
    action: dict[str, Any] = {key: data[key] for key in ("action_id", "tool") if key in data}
    match event.type:
        case "run_started" | "guardrail_triggered" | "command_rejected" | "cancel_requested":
            details = dict(data)
            if event.type == "command_rejected":
                details["reason"] = event.text or ""
            return [(event.type, details)]
        case "plan_committed":
            return [("plan_accepted", dict(data))]
        case "approval_required":
            return [
                (
                    "approval_requested",
                    {
                        "action_id": item["action_id"],
                        "tool": item["tool"],
                        "args_sha256": args_sha256(item["args"]),
                        "tool_version": item["tool_version"],
                        "expires_at": item["expires_at"],
                    },
                )
                for item in data.get("actions", [])
            ]
        case "input_required":
            return [("input_requested", {"questions": list(data["questions"])})]
        case "plan_revised":
            return [("plan_revised", dict(data))]
        case "plan_approval_required":
            keys = ("action_id", "reason", "estimate", "expires_at")
            return [("plan_approval_requested", {key: data[key] for key in keys})]
        case "run_resumed":
            if "answered" in data:
                return [("input_received", {"question_id": data["answered"]})]
            entries: list[tuple[str, dict[str, Any]]] = [
                ("approval_expired", {"action_id": item}) for item in data.get("expired", [])
            ]
            if "decision" in data:
                entries.append((f"approval_{data['decision']}", {**action, "final": data["final"]}))
            return entries or [("run_resumed", {})]
        case "run_settled" if data.get("decision") == "approved":
            return [("action_executed", {**action, "result": data["result"]})]
        case "run_finished":
            name = "run_cancelled" if data.get("cancelled") else "run_finished"
            return [(name, {"status": event.status, **data})]
    return []


class HarnessService:
    """``actor`` on start, approve and deny is a credential when an authenticator is set.

    Without one it is a bare name with no roles, which the production policy does not accept as an
    approver.
    """

    def __init__(
        self,
        app: App,
        *,
        session_service: BaseSessionService,
        artifact_service: BaseArtifactService,
        authenticator: Authenticator | None = None,
        audit: AuditSink | None = None,
        signals: CancelSignals | None = None,
        index: RunIndex | None = None,
    ) -> None:
        self._app = app
        self._sessions = session_service
        self._artifacts = artifact_service
        self._authenticator = authenticator
        self._audit = audit
        self._signals = signals
        self._index = index

    @property
    def app_name(self) -> str:
        return self._app.name

    def start(
        self, *, user_id: str, session_id: str, goal: str, actor: str | None = None
    ) -> AsyncGenerator[HarnessEvent, None]:
        return self._command(user_id, session_id, Command(kind="start"), actor, goal)

    def resume(
        self, *, user_id: str, session_id: str, force: bool = False
    ) -> AsyncGenerator[HarnessEvent, None]:
        """Continue a run that stopped. ``force`` takes it from a process you know is dead."""
        return self.execute(user_id, session_id, Command(kind="resume", actor=user_id), force=force)

    def approve(
        self, *, user_id: str, session_id: str, action_id: str, actor: str
    ) -> AsyncGenerator[HarnessEvent, None]:
        return self._command(
            user_id, session_id, Command(kind="approve", action_id=action_id), actor
        )

    def deny(
        self, *, user_id: str, session_id: str, action_id: str, actor: str
    ) -> AsyncGenerator[HarnessEvent, None]:
        return self._command(user_id, session_id, Command(kind="deny", action_id=action_id), actor)

    def approve_plan(
        self, *, user_id: str, session_id: str, action_id: str, actor: str
    ) -> AsyncGenerator[HarnessEvent, None]:
        command = Command(kind="approve_plan", action_id=action_id)
        return self._command(user_id, session_id, command, actor)

    def deny_plan(
        self, *, user_id: str, session_id: str, action_id: str, actor: str
    ) -> AsyncGenerator[HarnessEvent, None]:
        command = Command(kind="deny_plan", action_id=action_id)
        return self._command(user_id, session_id, command, actor)

    def answer(
        self,
        *,
        user_id: str,
        session_id: str,
        answer: str,
        question_id: str | None = None,
        actor: str | None = None,
    ) -> AsyncGenerator[HarnessEvent, None]:
        """Answer an open question. Only the person who started the run may do this."""
        command = Command(kind="answer", answer=answer, question_id=question_id)
        return self._command(user_id, session_id, command, actor)

    async def cancel(self, *, user_id: str, session_id: str) -> AsyncGenerator[HarnessEvent, None]:
        """Stop the run.

        If a process is driving it and cancel signals are configured, this asks that process to stop
        and yields ``cancel_requested``. The run's own stream then ends with ``run_finished``.
        """
        command = Command(kind="cancel", actor=user_id)
        session = await self.load_session(user_id, session_id)
        raw = session.state.get(RUN_KEY) if session is not None else None
        if (
            self._signals is not None
            and session is not None
            and raw is not None
            and is_live(read_lease(session.state), time.time())
        ):
            run = RunState.model_validate(raw)
            await self._signals.request(run.run_id, actor=user_id)
            event = HarnessEvent(
                type="cancel_requested",
                run_id=run.run_id,
                status=run.status.value,
                text=None,
                data={},
            )
            await self._record(event, user_id, session_id, command)
            yield event
            return
        async with aclosing(self.execute(user_id, session_id, command, force=True)) as events:
            async for event in events:
                yield event

    async def identify(self, command: Command, user_id: str, credential: str | None) -> Command:
        """Attach the verified identity to a command."""
        if self._authenticator is None:
            actor = Actor(id=credential or user_id)
        elif credential is None:
            # Falling back to user_id would give one person two names, and so a way past four eyes.
            raise PermissionError(f"{command.kind} requires the caller's credential")
        else:
            actor = await self._authenticator(credential)
        return command.model_copy(
            update={"actor": actor.id, "roles": actor.roles, "tenant_id": actor.tenant_id}
        )

    async def _command(
        self,
        user_id: str,
        session_id: str,
        command: Command,
        credential: str | None,
        message: str | None = None,
    ) -> AsyncGenerator[HarnessEvent, None]:
        command = await self.identify(command, user_id, credential)
        async with aclosing(self.execute(user_id, session_id, command, message)) as events:
            async for event in events:
                yield event

    async def _record(
        self, event: HarnessEvent, user_id: str, session_id: str, command: Command
    ) -> None:
        if self._audit is None:
            return
        for name, details in audit_entries(event):
            await self._audit.emit(
                AuditEntry(
                    event=name,
                    run_id=event.run_id,
                    user_id=user_id,
                    session_id=session_id,
                    tenant_id=command.tenant_id,
                    actor=command.actor,
                    details={
                        key: redact(value) if isinstance(value, str) else value
                        for key, value in details.items()
                    },
                )
            )

    async def load_session(self, user_id: str, session_id: str) -> Session | None:
        """Read the session's state. Its events are left out."""
        return await self._sessions.get_session(
            app_name=self._app.name,
            user_id=user_id,
            session_id=session_id,
            config=GetSessionConfig(num_recent_events=1),
        )

    async def state(self, *, user_id: str, session_id: str) -> RunState | None:
        session = await self.load_session(user_id, session_id)
        raw = session.state.get(RUN_KEY) if session is not None else None
        return RunState.model_validate(raw) if raw is not None else None

    async def execute(
        self,
        user_id: str,
        session_id: str,
        command: Command,
        message: str | None = None,
        *,
        force: bool = False,
    ) -> AsyncGenerator[HarnessEvent, None]:
        """Run a command whose actor is already verified.

        Raises ``SessionBusy`` if a live process holds the session. This has to happen before the
        command is stored: storing anything would make that process's next commit fail.
        """
        if not force:
            session = await self.load_session(user_id, session_id)
            if session is not None and is_live(read_lease(session.state), time.time()):
                raise SessionBusy(f"session {session_id!r} is being driven by another process")
        ref = RunRef(self._app.name, user_id, session_id)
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
                        if self._index is not None and LEASE_KEY in event.actions.state_delta:
                            lease = event.actions.state_delta[LEASE_KEY]
                            if lease is None:
                                await self._index.remove(ref)
                            else:
                                await self._index.touch(ref, lease["expires_at"])
                        if metadata["type"] == "heartbeat":
                            continue
                        parts = event.content.parts if event.content is not None else None
                        text = [
                            part.text
                            for part in parts or ()
                            if part.text is not None and not part.thought
                        ]
                        released = HarnessEvent(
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
                        # The orchestrator waits for the next pull, so this record is on disk before
                        # the approved tool runs. If it cannot be written, the tool never runs.
                        await self._record(released, user_id, session_id, command)
                        yield released
        except (StaleSessionError, AlreadyExistsError) as exc:
            raise SessionBusy(f"session {session_id!r} was updated by another writer") from exc
