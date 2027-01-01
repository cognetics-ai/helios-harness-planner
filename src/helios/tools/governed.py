"""Apply attempt policy to domain tool calls before execution."""

import json
from collections.abc import Awaitable, Callable, Collection
from copy import deepcopy
from time import monotonic, time
from typing import Any

from google.adk.tools.base_tool import BaseTool
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_context import ToolContext
from google.genai.types import FunctionDeclaration

from helios.artifacts import ArtifactStore
from helios.config import HarnessConfig
from helios.contracts import OutcomeStatus, PendingAction, ToolCallRecord, WorkerOutcome
from helios.guard import AttemptGuard
from helios.redaction import redact
from helios.rendering import untrusted as wrap_untrusted
from helios.tools.egress import check_arguments
from helios.tools.execution import action_id, args_sha256, execute
from helios.tools.registry import Effect, ToolSpec, tool_version

_ARGS_CHARS = 300


def fit(text: str, limit: int) -> str:
    """Cut text to a storable size. The worker is told where it was cut."""
    data = text.encode("utf-8")
    if len(data) <= limit:
        return text
    return data[:limit].decode("utf-8", errors="ignore") + "\n[cut: the output was too large]"


async def render_observation(
    data: object, *, untrusted: bool, limit: int, spill: Callable[[str], Awaitable[str]]
) -> dict[str, Any]:
    """Turn tool output into what a model may see: bounded, and labelled when it is untrusted.

    ``spill`` stores the full text of an oversized result and returns the artifact's name.
    """
    try:
        serialized = json.dumps(data, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        try:
            serialized = json.dumps(data, ensure_ascii=False, default=str)
            data = json.loads(serialized)
        except (TypeError, ValueError, RecursionError) as exc:
            # The tool did run. Say so, or the worker may repeat a completed write.
            return {
                "status": "error",
                "error": f"the tool ran, but its result is not valid JSON: {exc}"[:500],
            }
    observation: dict[str, Any] = {"status": "ok", "untrusted": untrusted}
    if len(serialized) > limit:
        observation.update(truncated=True, artifact=await spill(serialized))
        data = serialized[:limit]
    elif untrusted and not isinstance(data, str):
        data = serialized
    observation["data"] = wrap_untrusted(data) if untrusted and isinstance(data, str) else data
    return observation


def describe_tool(spec: ToolSpec) -> str:
    """Write the description that a worker sees."""
    parts = [spec.description]
    if spec.when_not_to_use:
        parts.append(f"Do not use it when: {spec.when_not_to_use}")
    for example in spec.examples:
        note = f" ({example.note})" if example.note else ""
        parts.append(f"Example: {json.dumps(example.args, ensure_ascii=False)}{note}")
    return "\n\n".join(parts)


def summarize_arguments(args: dict[str, Any]) -> str:
    """Describe a call for the verifier: short, and without secrets."""
    text = redact(json.dumps(args, ensure_ascii=False, sort_keys=True))
    return text if len(text) <= _ARGS_CHARS else f"{text[:_ARGS_CHARS]}..."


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
        requested_by: str = "",
        decided: Collection[str] = (),
    ) -> None:
        super().__init__(name=spec.name, description=describe_tool(spec))
        self._spec = spec
        self._guard = guard
        self._store = store
        self._config = config
        self._run_id = run_id
        self._milestone_id = milestone_id
        self._scope = scope
        self._requested_by = requested_by
        self._decided = decided

    def _get_declaration(self) -> FunctionDeclaration | None:
        if self._spec.source == "local" and self._spec.name == self._spec.fn.__name__:
            # ADK's own reading of a Python function, which providers are known to accept.
            declaration = FunctionTool(self._spec.fn)._get_declaration()
            if declaration is not None:
                declaration.description = self.description
            return declaration
        return FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters_json_schema=self._spec.args_schema,
        )

    async def run_async(self, *, args: dict[str, Any], tool_context: ToolContext) -> dict[str, Any]:
        started = monotonic()
        try:
            digest = args_sha256(args)
        except (TypeError, ValueError):
            self._guard.admit(self.name, "invalid")
            return {"status": "error", "error": "the arguments are not valid JSON"}
        record = ToolCallRecord(tool=self.name, args_sha256=digest, status="error", duration_ms=0)
        record.args_summary = summarize_arguments(args)
        try:
            denial = self._guard.admit(self.name, digest) or check_arguments(self._spec, args)
            call_number = self._guard.tool_calls
            record.call_id = f"call{call_number}"
            if denial is not None:
                record.status = "denied"
                return {"status": "denied", "error": denial}

            key = action_id(self._run_id, self._milestone_id, self.name, args)
            reason = self._approval_reason()
            if reason is not None and key in self._decided:
                record.status = "denied"
                return {
                    "status": "denied",
                    "error": "this exact action was already decided. See approved_action_results",
                }
            if reason is not None:
                now = time()
                pending = PendingAction(
                    action_id=key,
                    milestone_id=self._milestone_id,
                    tool=self.name,
                    args=deepcopy(args),
                    reason=reason,
                    requested_by=self._requested_by,
                    created_at=now,
                    expires_at=now + self._config.approval_ttl_s,
                    tool_version=tool_version(self._spec),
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

            # Set before rendering: whatever happens to the output, the effect has taken place.
            record.status = "ok"

            async def spill(text: str) -> str:
                name = f"call{call_number}.txt"
                self._guard.artifacts[name] = await self._store.put(
                    f"{self._scope}.obs", name, fit(text, self._config.max_artifact_bytes)
                )
                return name

            observation = await render_observation(
                result["data"],
                untrusted=self._spec.untrusted_output,
                limit=self._config.max_observation_chars,
                spill=spill,
            )
            return {**observation, "call_id": record.call_id}
        finally:
            record.duration_ms = int((monotonic() - started) * 1000)
            self._guard.ledger.append(record)

    def _approval_reason(self) -> str | None:
        if self._spec.effect == Effect.IRREVERSIBLE:
            return "irreversible tool requires approval"
        if self._spec.effect == Effect.WRITE and self._guard.tainted:
            return "writes in a tainted attempt require approval"
        if self._spec.effect == Effect.WRITE and not self._spec.idempotent:
            return "a write that cannot be repeated safely requires approval"
        return None
