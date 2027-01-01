"""Data models for structured model replies and harness records."""

from enum import StrEnum, auto
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Wire(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Criterion(Wire):
    id: str
    kind: Literal["semantic", "artifact_exists", "artifact_contains", "artifact_json_schema"]
    description: str
    artifact: str | None
    expected: str | None


class MilestoneSpec(Wire):
    id: str
    title: str
    objective: str
    depends_on: list[str]
    allowed_tools: list[str]
    expected_artifacts: list[str]
    acceptance_criteria: list[Criterion]


class PlanDraft(Wire):
    direct_answer: str | None
    assumptions: list[str]
    milestones: list[MilestoneSpec]


class Judgement(Wire):
    criterion_id: str
    passed: bool
    evidence: str


class VerifierReport(Wire):
    judgements: list[Judgement]
    feedback: str


class ArtifactRef(Record):
    name: str
    key: str
    version: int
    sha256: str
    size: int


class MemoryEntry(Record):
    milestone_id: str
    title: str
    summary: str
    artifacts: list[ArtifactRef]
    tainted: bool


class ToolCallRecord(Record):
    tool: str
    args_sha256: str
    status: Literal["ok", "error", "denied", "approval_required"]
    duration_ms: int


class Actor(Record):
    """Who sent a command. Roles come from the host's authentication, never from message text."""

    id: str
    roles: list[str] = Field(default_factory=list)
    tenant_id: str | None = None


class ApprovalRecord(Record):
    action_id: str
    tool: str
    args_sha256: str
    decision: Literal["approved", "denied", "expired"]
    actor: str
    decided_at: float = 0.0
    result: Literal["ok", "error", "unknown"] | None = None


class PendingAction(Record):
    action_id: str
    milestone_id: str
    tool: str
    args: dict[str, Any]
    reason: str
    requested_by: str = ""
    created_at: float = 0.0
    expires_at: float | None = None
    tool_version: str = ""
    approvals: list[ApprovalRecord] = Field(default_factory=list)


class HistoryEntry(Record):
    goal: str
    answer: str
    tainted: bool = False


class OutcomeStatus(StrEnum):
    FINISHED = auto()
    BLOCKED = auto()
    BUDGET_EXHAUSTED = auto()
    NEEDS_APPROVAL = auto()
    NO_FINISH = auto()
    ERROR = auto()


class WorkerOutcome(Record):
    status: OutcomeStatus
    summary: str = ""
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    ledger: list[ToolCallRecord] = Field(default_factory=list)
    pending: PendingAction | None = None
    detail: str = ""
    turns: int = 0
    tokens: int = 0
    tainted: bool = False


class GateDecision(Record):
    passed: bool
    judgements: list[Judgement]
    feedback: str
    tokens: int = 0


class MilestoneStatus(StrEnum):
    PENDING = auto()
    RUNNING = auto()
    AWAITING_APPROVAL = auto()
    PASSED = auto()
    FAILED = auto()


class MilestoneState(Record):
    spec: MilestoneSpec
    status: MilestoneStatus = MilestoneStatus.PENDING
    attempts: int = 0
    feedback: str = ""
    carryover: list[str] = Field(default_factory=list)
    carried_artifacts: list[ArtifactRef] = Field(default_factory=list)
    pending: PendingAction | None = None
    # Sticky: a later attempt works from what a tainted one left behind.
    tainted: bool = False


class RunStatus(StrEnum):
    PLANNING = auto()
    EXECUTING = auto()
    PAUSED = auto()
    SYNTHESIZING = auto()
    SUCCEEDED = auto()
    FAILED = auto()


class RunState(Record):
    schema_version: Literal[1] = 1
    run_id: str
    goal: str
    requested_by: str = ""
    tenant_id: str | None = None
    status: RunStatus = RunStatus.PLANNING
    milestones: dict[str, MilestoneState] = Field(default_factory=dict)
    retired_ids: list[str] = Field(default_factory=list)
    replans: int = 0
    replan_reason: str = ""
    tokens: int = 0
    cost_usd: float = 0.0
    active_seconds: float = 0.0
    approvals: list[ApprovalRecord] = Field(default_factory=list)
    final_answer: str = ""
    failure: str = ""
    # The plan was written by a planner that had read untrusted text.
    plan_tainted: bool = False
    flags: list[str] = Field(default_factory=list)
    # An approved call that has started. It stays set if the process dies before the result.
    executing: ApprovalRecord | None = None
    recoveries: int = 0
    command_id: str = ""


class Command(Record):
    kind: Literal["start", "resume", "approve", "deny", "cancel"]
    # The queue job that carries this command, so that a second delivery is recognised.
    id: str = ""
    # Set by the sweeper. Nobody asked for this resume, so they are limited.
    automatic: bool = False
    action_id: str | None = None
    actor: str = "user"
    roles: list[str] = Field(default_factory=list)
    tenant_id: str | None = None
