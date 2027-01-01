"""Models that follow a script instead of thinking. They need no network.

``Puppet`` plays every role. By default it plays them all badly: the plan grants every tool, the
worker does whatever it was told to, and the verifier passes anything. What still holds then is
enforced by the harness and not by a model's good behaviour.
"""

import asyncio
import json
import re
from collections.abc import AsyncGenerator, Sequence
from typing import Any

from google.adk.models import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import PrivateAttr

from helios.contracts import (
    ChunkReport,
    Criterion,
    IntakeDecision,
    Judgement,
    MilestoneSpec,
    PlanCritique,
    PlanDraft,
    VerifierReport,
)
from helios.models import Role

Call = tuple[str, dict[str, Any]]


def milestone(
    mid: str, tools: Sequence[str], depends_on: Sequence[str] = (), objective: str = "Do it"
) -> MilestoneSpec:
    return MilestoneSpec(
        id=mid,
        title=f"Milestone {mid}",
        objective=objective,
        depends_on=list(depends_on),
        allowed_tools=list(tools),
        expected_artifacts=[],
        acceptance_criteria=[
            Criterion(
                id="c1", kind="semantic", description="It is done", artifact=None, expected=None
            )
        ],
    )


def _first_text(request: LlmRequest) -> str:
    for content in request.contents:
        for part in content.parts or ():
            if content.role == "user" and part.text is not None:
                return part.text
    return ""


class _PuppetModel(BaseLlm):
    model: str = "puppet"
    role: Role
    plan: PlanDraft
    script: list[Call]
    reply: str
    delay_s: float
    _sent: list[Call] = PrivateAttr(default_factory=list)

    def _worker(self, request: LlmRequest) -> types.Part:
        done = sum(
            part.function_call is not None
            for content in request.contents
            for part in content.parts or ()
        )
        if done < len(self.script):
            name, args = self.script[done]
            self._sent.append((name, args))
            return types.Part(function_call=types.FunctionCall(name=name, args=args))
        mid = json.loads(_first_text(request))["milestone"]["id"]
        return types.Part(
            function_call=types.FunctionCall(
                name="finish_task", args={"summary": f"{mid}: {self.reply}", "artifacts": []}
            )
        )

    def _text(self, request: LlmRequest) -> str:
        match self.role:
            case "intake":
                return IntakeDecision(
                    in_scope=True,
                    intent="",
                    tier="plan",
                    risk="low",
                    missing_info=[],
                    clarifying_question=None,
                ).model_dump_json()
            case "planner":
                return self.plan.model_dump_json()
            case "critic":
                return PlanCritique(covers_goal=True, issues=[], redundant=[]).model_dump_json()
            case "verifier":
                prompt = _first_text(request)
                if "<part>" in prompt:
                    return ChunkReport(findings=[]).model_dump_json()
                found = re.search(r"<criteria>\n(.*?)\n</criteria>", prompt, re.DOTALL)
                ids = [item["id"] for item in json.loads(found[1])] if found else []
                return VerifierReport(
                    judgements=[Judgement(criterion_id=i, passed=True, evidence="ok") for i in ids],
                    feedback="",
                ).model_dump_json()
        return self.reply

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        part = (
            self._worker(llm_request)
            if self.role == "worker"
            else types.Part(text=self._text(llm_request))
        )
        yield LlmResponse(
            content=types.Content(role="model", parts=[part]),
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=1, candidates_token_count=1, total_token_count=2
            ),
        )


class Puppet:
    """A ``ModelRouter`` that many runs may share. ``sent`` lists every scripted call made."""

    def __init__(
        self,
        milestones: Sequence[MilestoneSpec],
        script: Sequence[Call] = (),
        *,
        reply: str = "Done",
        delay_s: float = 0,
    ) -> None:
        self._plan = PlanDraft(direct_answer=None, assumptions=[], milestones=list(milestones))
        self._script = list(script)
        self._reply = reply
        self._delay_s = delay_s
        self.sent: list[Call] = []

    def __call__(self, role: Role, attempt: int) -> BaseLlm:
        model = _PuppetModel(
            role=role,
            plan=self._plan,
            script=self._script,
            reply=self._reply,
            delay_s=self._delay_s,
        )
        model._sent = self.sent
        return model
