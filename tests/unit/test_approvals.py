import pytest

from helios.approvals import DevelopmentPolicy, StaticApprovalPolicy, default_policy, refusal
from helios.config import HarnessConfig, RoleGrant
from helios.contracts import Actor, ApprovalRecord, PendingAction
from helios.tools.registry import Effect, ToolRegistry, ToolSpec, tool_version


async def publish(title: str) -> str:
    """Publish a report."""
    return title


async def save(title: str) -> str:
    """Save a draft."""
    return title


PUBLISH = ToolSpec(publish, Effect.IRREVERSIBLE, idempotent=True)
SAVE = ToolSpec(save, Effect.WRITE, idempotent=True)
ALICE = Actor(id="alice", roles=["approver"])


def _action(**changes: object) -> PendingAction:
    values = {
        "action_id": "a1",
        "milestone_id": "m1",
        "tool": "publish",
        "args": {"title": "Draft"},
        "reason": "irreversible",
        "requested_by": "bob",
        "expires_at": 100.0,
        "tool_version": tool_version(PUBLISH),
    }
    return PendingAction.model_validate({**values, **changes})


def _refusal(action: PendingAction, actor: Actor = ALICE, now: float = 50.0) -> str | None:
    policy = StaticApprovalPolicy(HarnessConfig())
    return refusal(policy, actor, action, PUBLISH, version=tool_version(PUBLISH), now=now)


def test_valid_approval_is_accepted() -> None:
    assert _refusal(_action()) is None


@pytest.mark.parametrize(
    ("action", "actor", "now", "reason"),
    [
        (_action(), ALICE, 100.0, "expired"),
        (_action(tool_version="old"), ALICE, 50.0, "changed"),
        (_action(), Actor(id="alice"), 50.0, "not allowed"),
        (_action(), Actor(id="alice", roles=["viewer"]), 50.0, "not allowed"),
        (_action(requested_by="alice"), ALICE, 50.0, "requested the run"),
        (
            _action(
                approvals=[
                    ApprovalRecord(
                        action_id="a1",
                        tool="publish",
                        args_sha256="x",
                        decision="approved",
                        actor="alice",
                    )
                ]
            ),
            ALICE,
            50.0,
            "already approved",
        ),
    ],
)
def test_refusals(action: PendingAction, actor: Actor, now: float, reason: str) -> None:
    assert reason in (_refusal(action, actor, now) or "")


def test_roles_limit_effects_and_tools() -> None:
    config = HarnessConfig(
        approval_roles={
            "editor": RoleGrant(effects=("write",)),
            "publisher": RoleGrant(effects=("irreversible",), tools=("other",)),
        }
    )
    policy = StaticApprovalPolicy(config)
    editor = Actor(id="e", roles=["editor", "publisher"])
    assert policy.can_approve(editor, _action(tool="save"), SAVE)
    assert not policy.can_approve(editor, _action(), PUBLISH)


def test_default_policy_is_strict_unless_dev() -> None:
    production = default_policy(HarnessConfig())
    assert isinstance(production, StaticApprovalPolicy)
    assert production.required_approvals(PUBLISH) == 2
    assert production.required_approvals(SAVE) == 1
    assert not production.allows_self_approval(PUBLISH)
    assert isinstance(default_policy(HarnessConfig(env="dev")), DevelopmentPolicy)


def test_tool_version_follows_policy_and_source() -> None:
    assert tool_version(PUBLISH) == tool_version(ToolSpec(publish, Effect.IRREVERSIBLE, True))
    assert tool_version(PUBLISH) != tool_version(ToolSpec(publish, Effect.WRITE, idempotent=True))

    async def other(title: str) -> str:
        """Publish a report."""
        return title + "!"

    other.__qualname__, other.__module__ = publish.__qualname__, publish.__module__
    assert tool_version(PUBLISH) != tool_version(ToolSpec(other, Effect.IRREVERSIBLE, True))


def test_read_tools_with_a_url_must_declare_hosts() -> None:
    async def fetch(page_url: str) -> str:
        """Fetch a page."""
        return page_url

    with pytest.raises(ValueError, match="allowed_hosts"):
        ToolRegistry(ToolSpec(fetch, Effect.READ))
    ToolRegistry(ToolSpec(fetch, Effect.READ, allowed_hosts=("example.test",)))
    ToolRegistry(ToolSpec(fetch, Effect.READ, allow_free_url=True))
