"""Worker exits and access to the artifacts available during an attempt."""

from collections.abc import Awaitable, Callable, Mapping
from functools import wraps

from google.adk.tools.tool_context import ToolContext

from helios.artifacts import ArtifactStore
from helios.contracts import ArtifactRef, Decision, MilestoneSpec, OutcomeStatus, WorkerOutcome
from helios.errors import RecoverableFault
from helios.guard import AttemptGuard

_DECISION_CHARS = 500
_MAX_DECISIONS = 10

_ToolResult = dict[str, object]
_ControlTool = Callable[..., Awaitable[_ToolResult]]


def _typed(**expected: type) -> Callable[[_ControlTool], _ControlTool]:
    """Turn wrong argument types into an observation. They are the model's mistake, not ours."""

    def decorate(tool: _ControlTool) -> _ControlTool:
        @wraps(tool)
        async def checked(**kwargs: object) -> _ToolResult:
            errors = [
                f"{name} must be a {kind.__name__}"
                for name, kind in expected.items()
                if not isinstance(kwargs.get(name), kind)
            ]
            artifacts = kwargs.get("artifacts")
            if isinstance(artifacts, list) and not all(isinstance(x, str) for x in artifacts):
                errors.append("artifacts must contain only names")
            if errors:
                return {"status": "rejected", "errors": errors}
            return await tool(**kwargs)

        return checked

    return decorate


def control_tools(
    spec: MilestoneSpec,
    guard: AttemptGuard,
    store: ArtifactStore,
    scope: str,
    inputs: Mapping[str, ArtifactRef],
    *,
    may_ask: bool = False,
    may_decide: bool = False,
    resources: Mapping[str, Callable[[], str]] | None = None,
) -> list[_ControlTool]:
    expected = set(spec.expected_artifacts)
    written: dict[str, ArtifactRef] = {}
    summary_limit = guard._config.max_summary_chars
    page_chars = guard._config.max_observation_chars

    def artifact_denial() -> _ToolResult | None:
        if guard.outcome is not None:
            return {"status": "denied", "error": "attempt has ended"}
        if guard.closing:
            return {
                "status": "denied",
                "error": "artifact tools are unavailable on the closing turn",
            }
        return None

    @_typed(summary=str, artifacts=list)
    async def finish_task(
        summary: str, artifacts: list[str], tool_context: ToolContext
    ) -> _ToolResult:
        """Finish the milestone successfully. Call this tool alone after writing the deliverables.

        Args:
            summary: A brief account of the work completed and its result.
            artifacts: Names of written deliverables, including every expected artifact.
        """
        errors: list[str] = []
        if guard.outcome is not None:
            errors.append("attempt has ended")
        if guard.calls_in_turn > 1:
            errors.append("finish_task must be the only tool call in its turn")
        if not summary.strip():
            errors.append("summary must not be blank")
        if len(summary) > summary_limit:
            errors.append(f"summary exceeds the limit of {summary_limit} characters")
        selected = dict.fromkeys(artifacts)
        for name in selected:
            if name not in written:
                errors.append(f"artifact {name!r} has not been written")
        for name in spec.expected_artifacts:
            if name not in selected:
                errors.append(f"missing expected artifact {name!r}")
        if errors:
            return {"status": "rejected", "errors": errors}

        guard.finish(
            WorkerOutcome(
                status=OutcomeStatus.FINISHED,
                summary=summary,
                artifacts=[written[name] for name in selected],
                tainted=guard.tainted,
            )
        )
        tool_context.actions.skip_summarization = True
        return {"status": "accepted"}

    @_typed(reason=str)
    async def report_blocked(reason: str, tool_context: ToolContext) -> _ToolResult:
        """End the attempt when the milestone cannot be completed as written.

        Args:
            reason: The specific obstacle that prevents completion.
        """
        if guard.outcome is not None:
            return {"status": "rejected", "errors": ["attempt has ended"]}

        guard.finish(
            WorkerOutcome(status=OutcomeStatus.BLOCKED, detail=reason, tainted=guard.tainted)
        )
        tool_context.actions.skip_summarization = True
        return {"status": "accepted"}

    @_typed(question=str)
    async def ask_user(question: str, tool_context: ToolContext) -> _ToolResult:
        """Ask the user one question and stop until they answer. Use it only if you cannot go on.

        Args:
            question: One specific question, with the options if there are any.
        """
        errors = []
        if guard.outcome is not None:
            errors.append("attempt has ended")
        if guard.calls_in_turn > 1:
            errors.append("ask_user must be the only tool call in its turn")
        if not question.strip():
            errors.append("question must not be blank")
        if len(question) > summary_limit:
            errors.append(f"question exceeds the limit of {summary_limit} characters")
        if errors:
            return {"status": "rejected", "errors": errors}

        guard.finish(
            WorkerOutcome(
                status=OutcomeStatus.NEEDS_INPUT, question=question, tainted=guard.tainted
            )
        )
        tool_context.actions.skip_summarization = True
        return {"status": "accepted"}

    @_typed(key=str, value=str, rationale=str)
    async def record_decision(key: str, value: str, rationale: str) -> _ToolResult:
        """Record a choice that other milestones must follow, such as a name, format or unit.

        Args:
            key: A short name for what was decided, for example "report_format".
            value: The choice.
            rationale: Why, in one sentence.
        """
        key = key.strip().lower()
        errors = []
        if guard.outcome is not None:
            errors.append("attempt has ended")
        if not key or not value.strip():
            errors.append("key and value must not be blank")
        if max(len(key), len(value), len(rationale)) > _DECISION_CHARS:
            errors.append(f"key, value and rationale are limited to {_DECISION_CHARS} characters")
        if key not in guard.decisions and len(guard.decisions) >= _MAX_DECISIONS:
            errors.append(f"an attempt may record {_MAX_DECISIONS} decisions")
        if errors:
            return {"status": "rejected", "errors": errors}
        guard.decisions[key] = Decision(
            key=key, value=value.strip(), rationale=rationale, milestone_id=spec.id
        )
        return {"status": "recorded"}

    @_typed(name=str, content=str)
    async def write_artifact(name: str, content: str) -> _ToolResult:
        """Save a text deliverable under one of this milestone's expected artifact names.

        Args:
            name: The exact expected artifact name.
            content: The complete text of the artifact.
        """
        denied = artifact_denial()
        if denied is not None:
            return denied
        if name not in expected:
            return {"status": "error", "error": f"artifact {name!r} is not an expected deliverable"}

        size, limit = len(content.encode("utf-8")), guard._config.max_artifact_bytes
        if size > limit:
            return {"status": "error", "error": f"artifact is {size} bytes; the limit is {limit}"}

        ref = await store.put(scope, name, content)
        previous = written.get(name)
        if previous is None or ref.version > previous.version:
            written[name] = ref
        return {"status": "ok", "name": name}

    @_typed(name=str, offset=int)
    async def read_artifact(name: str, offset: int) -> _ToolResult:
        """Read a page from a written deliverable, input, skill resource or spilled observation.

        Args:
            name: A deliverable, input, skill resource or observation name. Use
                obs/<name> to select a spilled observation when its name matches a deliverable.
            offset: The starting character offset. Start at zero, then use the returned next_offset.
        """
        denied = artifact_denial()
        if denied is not None:
            return denied
        if offset < 0:
            return {"status": "error", "error": "offset must be non-negative"}
        ref: ArtifactRef | None = None
        content: str | None = None
        if resources and name in resources:
            try:
                content = resources[name]()
            except (OSError, ValueError):
                return {"status": "error", "error": f"resource {name!r} is unreadable"}
        elif name.startswith("obs/"):
            ref = guard.artifacts.get(name.removeprefix("obs/"))
        else:
            ref = written.get(name) or inputs.get(name) or guard.artifacts.get(name)
        if content is None:
            if ref is None:
                return {"status": "error", "error": f"unknown artifact {name!r}"}
            try:
                content = await store.get(ref)
            except (FileNotFoundError, ValueError, RecoverableFault):
                return {"status": "error", "error": f"artifact {name!r} is missing or unreadable"}

        end = offset + page_chars
        return {
            "status": "ok",
            "content": content[offset:end],
            "offset": offset,
            "total_chars": len(content),
            "next_offset": end if end < len(content) else None,
        }

    tools: list[_ControlTool] = [finish_task, report_blocked, write_artifact, read_artifact]
    if may_ask:
        tools.append(ask_user)
    if may_decide:
        tools.append(record_decision)
    return tools
