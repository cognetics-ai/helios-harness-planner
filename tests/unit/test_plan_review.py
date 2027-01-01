import pytest

from helios.config import HarnessConfig, ModelPrice
from helios.contracts import (
    Clarification,
    IntakeDecision,
    MilestoneState,
    MilestoneStatus,
    PlanCritique,
    PlanDraft,
    RunState,
    RunStatus,
)
from helios.intake import single_milestone
from helios.plan_review import (
    approval_request,
    compare_plans,
    critique_plan,
    estimate_plan,
    plan_id,
)
from helios.planning import PlanInvalid, validate_plan
from helios.structured import RoleFailed
from tests.e2e.test_success import _milestone
from tests.support.scripted_llm import ScriptedLlm, text


def _run(*specs: object, **fields: object) -> RunState:
    return RunState(
        run_id="run",
        goal="The goal",
        status=RunStatus.EXECUTING,
        milestones={spec.id: MilestoneState(spec=spec) for spec in specs},  # type: ignore[attr-defined]
        **fields,  # type: ignore[arg-type]
    )


def _priced(**fields: object) -> HarnessConfig:
    prices = {name: ModelPrice(input=10, output=10) for name in HarnessConfig().models()}
    return HarnessConfig(model_prices=prices, **fields)  # type: ignore[arg-type]


def test_estimate_follows_the_shape_of_the_plan() -> None:
    config = HarnessConfig(max_iterations=5, max_parallel=2, estimated_tokens_per_call=1000)
    chain = estimate_plan(_run(_milestone("m1"), _milestone("m2", "m1")), config)
    wide = estimate_plan(_run(_milestone("m1"), _milestone("m2")), config)
    crowded = estimate_plan(_run(*(_milestone(f"m{i}") for i in range(1, 4))), config)

    # Three worker calls and one gate call for each milestone, then the reply.
    assert chain.model_calls == wide.model_calls == 9 and chain.tokens == 9000
    assert chain.seconds == (2 * 4 + 1) * 8 and wide.seconds == (1 * 4 + 1) * 8
    assert crowded.seconds == chain.seconds, "the third one has to wait for a slot"
    assert chain.cost_usd is None, "an unknown price is not a price of zero"


def test_estimate_leaves_out_what_is_done() -> None:
    run = _run(_milestone("m1"), _milestone("m2", "m1"))
    run.milestones["m1"].status = MilestoneStatus.PASSED
    estimate = estimate_plan(run, _priced(estimated_tokens_per_call=1000))
    assert estimate.model_calls == 5
    assert estimate.cost_usd == pytest.approx(5 * 1000 * 10 / 1e6)


def test_expensive_plans_need_approval_once_per_price() -> None:
    config = _priced(plan_confirm_cost_usd=0.10, estimated_tokens_per_call=1000)
    run = _run(_milestone("m1"), requested_by="alice")
    assert approval_request(run, config, now=100) is None

    run.cost_usd = 0.08
    request = approval_request(run, config, now=100)
    assert request is not None
    assert request.reason == "the run is estimated to cost $0.13"
    assert (request.requested_by, request.created_at) == ("alice", 100)
    assert request.expires_at == 100 + config.approval_ttl_s
    assert request.action_id == plan_id(run)

    run.approved_cost_usd = request.args["total_cost_usd"]
    assert approval_request(run, config, now=100) is None
    run.cost_usd = 0.09
    assert approval_request(run, config, now=100) is not None


def test_high_risk_plans_need_approval() -> None:
    run = _run(_milestone("m1"))
    run.intake = IntakeDecision(
        in_scope=True,
        intent="",
        tier="plan",
        risk="high",
        missing_info=[],
        clarifying_question=None,
    )
    assert approval_request(run, HarnessConfig(), now=0) is not None
    assert approval_request(run, HarnessConfig(confirm_high_risk_plans=False), now=0) is None
    run.intake.risk = "medium"
    assert approval_request(run, HarnessConfig(), now=0) is None


def test_comparison_names_what_a_replan_changed() -> None:
    before = _run(_milestone("m1"), _milestone("m2"), _milestone("m3"))
    same = _milestone("m4")
    same.title = before.milestones["m2"].spec.title
    after = _run(_milestone("m1"), same, _milestone("m5"))
    assert compare_plans(before, after) == {
        "added": ["m5"],
        "removed": ["m3"],
        "changed": {"m2": "m4"},
    }


async def test_a_critique_must_say_what_is_wrong() -> None:
    draft = PlanDraft(direct_answer=None, assumptions=[], milestones=[_milestone("m2", "m1")])
    run = _run(_milestone("m1"))
    run.milestones["m1"].status = MilestoneStatus.PASSED
    run.clarifications = [Clarification(question="Which year?", answer="2030", source="run")]
    vague = PlanCritique(covers_goal=False, issues=[" "], redundant=[]).model_dump_json()
    clear = PlanCritique(covers_goal=False, issues=["No summary"], redundant=[]).model_dump_json()
    model = ScriptedLlm(text(clear), text(vague))

    critique, tokens = await critique_plan(
        run, draft, router=lambda _role, _attempt: model, config=HarnessConfig()
    )
    assert critique.issues == ["No summary"] and tokens == 15
    prompt = model.seen_text()
    assert "<completed>" in prompt and "Which year?" in prompt and "<plan>" in prompt
    with pytest.raises(RoleFailed, match="issues must name"):
        await critique_plan(
            run, draft, router=lambda _role, _attempt: model, config=HarnessConfig()
        )


def test_a_question_stands_alone_and_is_limited() -> None:
    def errors(may_ask: bool = True, **fields: object) -> str:
        draft = PlanDraft(
            **{  # type: ignore[arg-type]
                "direct_answer": None,
                "assumptions": [],
                "milestones": [],
                "clarifying_question": "Which one?",
                **fields,
            }
        )
        try:
            validate_plan(draft, tools=(), max_milestones=3, may_ask=may_ask)
        except PlanInvalid as exc:
            return str(exc)
        return ""

    assert errors() == ""
    assert "cannot accompany" in errors(milestones=[_milestone("m1")])
    assert "cannot accompany" in errors(direct_answer="x")
    assert "must be null or a question" in errors(clarifying_question=" ")
    assert "no more questions" in errors(may_ask=False)


def test_single_milestone_is_a_valid_plan_with_the_answers() -> None:
    run = _run(clarifications=[Clarification(question="Which year?", answer="2030", source="run")])
    draft = single_milestone(run, ["search"])
    validate_plan(draft, tools={"search"}, max_milestones=1)
    assert draft.milestones[0].objective == "The goal\nWhich year?\n2030"
