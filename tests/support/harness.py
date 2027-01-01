"""Drive the real orchestrator with isolated, deterministic model scripts."""

import json
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import aclosing
from typing import Any

from google.adk.apps import App
from google.adk.artifacts import BaseArtifactService, InMemoryArtifactService
from google.adk.events import Event
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import BaseSessionService, InMemorySessionService, Session
from google.genai import types
from pydantic import PrivateAttr

from helios.approvals import ApprovalPolicy, DevelopmentPolicy
from helios.capabilities.catalog import Capabilities
from helios.config import HarnessConfig
from helios.contracts import IntakeDecision, PlanCritique
from helios.models import Role
from helios.orchestrator import Orchestrator
from helios.tools.registry import ToolRegistry
from tests.support.scripted_llm import ScriptedLlm, Turn


def helios_metadata(event: Event) -> dict[str, Any]:
    return (event.custom_metadata or {}).get("helios", {})


class _WorkerModel(BaseLlm):
    model: str = "scripted_worker"
    _scripts: dict[str, ScriptedLlm] = PrivateAttr()

    def __init__(self, scripts: dict[str, ScriptedLlm]) -> None:
        super().__init__()
        self._scripts = scripts

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        brief = next(
            part.text
            for content in llm_request.contents
            if content.role == "user"
            for part in content.parts or ()
            if part.text is not None
        )
        mid = json.loads(brief)["milestone"]["id"]
        async with aclosing(
            self._scripts[mid].generate_content_async(llm_request, stream)
        ) as replies:
            async for reply in replies:
                yield reply


class _Always(BaseLlm):
    """Give the same reply every time and report no usage."""

    model: str = "scripted_front_end"
    reply: str

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=self.reply)]))


_FULL_PLAN = IntakeDecision(
    in_scope=True, intent="", tier="plan", risk="low", missing_info=[], clarifying_question=None
)
_NO_ISSUES = PlanCritique(covers_goal=True, issues=[], redundant=[])


class Harness:
    """Intake sends everything to the planner and the critic accepts every plan, unless scripted."""

    app_name = "helios_test"
    user_id = "tester"

    def __init__(
        self,
        *,
        planner: Sequence[Turn] = (),
        workers: Mapping[str, Sequence[Turn]] | None = None,
        verifier: Sequence[Turn] = (),
        synthesizer: Sequence[Turn] = (),
        intake: Sequence[Turn] | None = None,
        direct: Sequence[Turn] = (),
        critic: Sequence[Turn] | None = None,
        session_service: BaseSessionService | None = None,
        artifact_service: BaseArtifactService | None = None,
        registry: ToolRegistry | None = None,
        config: HarnessConfig | None = None,
        session_id: str = "session",
        policy: ApprovalPolicy | None = None,
        capabilities: Capabilities | None = None,
    ) -> None:
        self.planner = ScriptedLlm(*planner)
        self.verifier = ScriptedLlm(*verifier)
        self.synthesizer = ScriptedLlm(*synthesizer)
        self.intake = None if intake is None else ScriptedLlm(*intake)
        self.direct = ScriptedLlm(*direct)
        self.critic = None if critic is None else ScriptedLlm(*critic)
        self.workers = {mid: ScriptedLlm(*script) for mid, script in (workers or {}).items()}
        self._worker_model = _WorkerModel(self.workers)
        self.routes: list[tuple[Role, int]] = []
        self.session_service = (
            session_service if session_service is not None else InMemorySessionService()
        )
        self.artifact_service = (
            artifact_service if artifact_service is not None else InMemoryArtifactService()
        )
        self.session_id = session_id
        self.agent = Orchestrator(
            name="helios",
            config=config if config is not None else HarnessConfig(),
            registry=capabilities.tools if capabilities else registry or ToolRegistry(),
            capabilities=capabilities,
            router=self.route,
            # One approver unless a test is about the policy itself.
            policy=policy if policy is not None else DevelopmentPolicy(),
        )

    def route(self, role: Role, attempt: int) -> BaseLlm:
        if role == "intake" and self.intake is None:
            return _Always(reply=_FULL_PLAN.model_dump_json())
        if role == "critic" and self.critic is None:
            return _Always(reply=_NO_ISSUES.model_dump_json())
        self.routes.append((role, attempt))
        models: dict[Role, BaseLlm | None] = {
            "planner": self.planner,
            "worker": self._worker_model,
            "verifier": self.verifier,
            "synthesizer": self.synthesizer,
            "intake": self.intake,
            "direct": self.direct,
            "critic": self.critic,
        }
        model = models[role]
        assert model is not None
        return model

    async def session(self) -> Session:
        session = await self.session_service.get_session(
            app_name=self.app_name, user_id=self.user_id, session_id=self.session_id
        )
        if session is None:
            raise LookupError(f"session {self.session_id!r} has not been created")
        return session

    async def stream(self, message: str | None) -> AsyncGenerator[Event, None]:
        try:
            await self.session()
        except LookupError:
            await self.session_service.create_session(
                app_name=self.app_name, user_id=self.user_id, session_id=self.session_id
            )

        content = (
            None
            if message is None
            else types.Content(role="user", parts=[types.Part(text=message)])
        )
        async with Runner(
            app=App(name=self.app_name, root_agent=self.agent),
            session_service=self.session_service,
            artifact_service=self.artifact_service,
        ) as runner:
            async with aclosing(
                runner.run_async(
                    user_id=self.user_id, session_id=self.session_id, new_message=content
                )
            ) as events:
                async for event in events:
                    yield event

    async def run(self, message: str | None, *, stop_after: str | None = None) -> list[Event]:
        events = []
        async with aclosing(self.stream(message)) as stream:
            async for event in stream:
                events.append(event)
                if stop_after is not None and helios_metadata(event).get("type") == stop_after:
                    break
        return events
