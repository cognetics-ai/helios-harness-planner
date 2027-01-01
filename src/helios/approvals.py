"""Decide who may approve a side effect and how many people must agree."""

from typing import Protocol

from helios.config import HarnessConfig
from helios.contracts import Actor, PendingAction
from helios.tools.registry import Effect, ToolSpec


async def _start_plan() -> None:
    """Start the work in a proposed plan."""


# A plan is approved with the same policy as a tool. The colon keeps it apart from real tools.
PLAN_ACTION = "harness:plan"
PLAN_SPEC = ToolSpec(_start_plan, Effect.WRITE, idempotent=True)


class ApprovalPolicy(Protocol):
    def can_approve(self, actor: Actor, action: PendingAction, spec: ToolSpec) -> bool: ...

    def required_approvals(self, spec: ToolSpec) -> int: ...

    def allows_self_approval(self, spec: ToolSpec) -> bool: ...


class StaticApprovalPolicy:
    """Grant by role, from configuration. An actor without a configured role can approve nothing."""

    def __init__(self, config: HarnessConfig) -> None:
        self._config = config

    def can_approve(self, actor: Actor, action: PendingAction, spec: ToolSpec) -> bool:
        grants = (self._config.approval_roles.get(role) for role in actor.roles)
        return any(
            grant is not None
            and spec.effect.value in grant.effects
            and ("*" in grant.tools or action.tool in grant.tools)
            for grant in grants
        )

    def required_approvals(self, spec: ToolSpec) -> int:
        if spec.effect == Effect.IRREVERSIBLE:
            return self._config.irreversible_approvals
        return self._config.write_approvals

    def allows_self_approval(self, spec: ToolSpec) -> bool:
        return not self._config.four_eyes


class DevelopmentPolicy:
    """One person working alone: anyone may approve anything, once. Never use it in production."""

    def can_approve(self, actor: Actor, action: PendingAction, spec: ToolSpec) -> bool:
        return True

    def required_approvals(self, spec: ToolSpec) -> int:
        return 1

    def allows_self_approval(self, spec: ToolSpec) -> bool:
        return True


def default_policy(config: HarnessConfig) -> ApprovalPolicy:
    return DevelopmentPolicy() if config.env == "dev" else StaticApprovalPolicy(config)


def refusal(
    policy: ApprovalPolicy,
    actor: Actor,
    action: PendingAction,
    spec: ToolSpec,
    *,
    version: str,
    now: float,
) -> str | None:
    """Return why this approval cannot be accepted, or ``None``."""
    if action.expires_at is not None and now >= action.expires_at:
        return "the approval window has expired. Resume the run to have the action requested again"
    if action.tool_version and action.tool_version != version:
        return "the tool has changed since the request. Resume the run to have it requested again"
    if not policy.can_approve(actor, action, spec):
        return f"actor {actor.id!r} is not allowed to approve {action.tool!r}"
    if actor.id == action.requested_by and not policy.allows_self_approval(spec):
        return "the person who requested the run cannot approve its actions"
    if any(record.actor == actor.id for record in action.approvals):
        return f"actor {actor.id!r} has already approved this action"
    return None
