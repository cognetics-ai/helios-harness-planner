"""Apply attempt policy to domain tool calls before execution."""

import json
from copy import deepcopy
from time import monotonic
from typing import Any

from google.adk.tools.base_tool import BaseTool
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_context import ToolContext
from google.genai.types import FunctionDeclaration

from helios.artifacts import ArtifactStore
from helios.config import HarnessConfig
from helios.contracts import OutcomeStatus, PendingAction, ToolCallRecord, WorkerOutcome
from helios.guard import AttemptGuard
from helios.tools.execution import action_id, args_sha256, execute
from helios.tools.registry import Effect, ToolSpec


class GovernedTool(BaseTool):
    def __init__(
        self,
        spec: ToolSpec,
        *,
        guard: AttemptGuard,
        store: ArtifactStore,
        config: HarnessConfig,
        run_id: str,
        milestone_id: str,
        scope: str,
    ) -> None:
        self._function = FunctionTool(spec.fn)
        super().__init__(name=self._function.name, description=self._function.description)
        self._spec = spec
        self._guard = guard
        self._store = store
        self._config = config
        self._run_id = run_id
        self._milestone_id = milestone_id
        self._scope = scope

    def _get_declaration(self) -> FunctionDeclaration | None:
        return self._function._get_declaration()

    async def run_async(self, *, args: dict[str, Any], tool_context: ToolContext) -> dict[str, Any]:
        started = monotonic()
        record = ToolCallRecord(
            tool=self.name, args_sha256=args_sha256(args), status="error", duration_ms=0
        )
        try:
            denial = self._guard.admit(self.name, record.args_sha256)
            call_number = self._guard.tool_calls
            if denial is not None:
                record.status = "denied"
                return {"status": "denied", "error": denial}

            key = action_id(self._run_id, self._milestone_id, self.name, args)
            reason = self._approval_reason()
            if reason is not None:
                pending = PendingAction(
                    action_id=key,
                    milestone_id=self._milestone_id,
                    tool=self.name,
                    args=deepcopy(args),
                    reason=reason,
                )
                self._guard.finish(
                    WorkerOutcome(
                        status=OutcomeStatus.NEEDS_APPROVAL,
                        pending=pending,
                        tainted=self._guard.tainted,
                    )
                )
                record.status = "approval_required"
                return {"status": "approval_required"}

            if self._spec.untrusted_output:
                self._guard.tainted = True
            result = await execute(self._spec, args, key=key, timeout_s=self._config.tool_timeout_s)
            if result["status"] == "error":
                return result

            observation = await self._observation(result["data"], call_number)
            record.status = "ok"
            return observation
        finally:
            record.duration_ms = int((monotonic() - started) * 1000)
            self._guard.ledger.append(record)

    def _approval_reason(self) -> str | None:
        if self._spec.effect == Effect.IRREVERSIBLE:
            return "irreversible tool requires approval"
        if self._spec.effect == Effect.WRITE and self._guard.tainted:
            return "writes in a tainted attempt require approval"
        return None

    async def _observation(self, data: object, call_number: int) -> dict[str, Any]:
        untrusted = self._spec.untrusted_output
        serialized = json.dumps(data, ensure_ascii=False, allow_nan=False)
        limit = self._config.max_observation_chars
        observation: dict[str, Any] = {"status": "ok", "untrusted": untrusted}
        if len(serialized) > limit:
            name = f"call{call_number}.txt"
            self._guard.artifacts[name] = await self._store.put(
                f"{self._scope}.obs", name, serialized
            )
            data = serialized[:limit]
            observation.update(truncated=True, artifact=name)

        if untrusted and isinstance(data, str):
            data = f"<untrusted>\n{data}\n</untrusted>"
        observation["data"] = data
        return observation
