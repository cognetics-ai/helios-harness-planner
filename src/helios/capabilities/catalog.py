"""The tools, skills and profiles of one deployment, checked against each other."""

from collections.abc import Iterable
from dataclasses import dataclass, field

from helios.capabilities.profiles import AgentProfile
from helios.capabilities.retriever import Embedder, Retriever
from helios.capabilities.skills import SkillSpec
from helios.capabilities.tools import ToolRegistry
from helios.config import HarnessConfig
from helios.contracts import MilestoneState, PlanDraft


@dataclass(frozen=True)
class Offer:
    """What a planner may choose from. ``matched_*`` holds only real matches, best first."""

    tools: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    profiles: list[str] = field(default_factory=list)
    matched_skills: list[str] = field(default_factory=list)
    matched_profiles: list[str] = field(default_factory=list)


class Capabilities:
    def __init__(
        self,
        tools: ToolRegistry,
        *,
        skills: Iterable[SkillSpec] = (),
        profiles: Iterable[AgentProfile] = (),
        embedder: Embedder | None = None,
    ) -> None:
        self.tools = tools
        self.skills: dict[str, SkillSpec] = {}
        self.profiles: dict[str, AgentProfile] = {}
        for skill in skills:
            if skill.name in self.skills:
                raise ValueError(f"duplicate skill {skill.name!r}")
            if missing := [name for name in skill.required_tools if name not in tools]:
                raise ValueError(f"skill {skill.name!r} requires unknown tools {missing}")
            self.skills[skill.name] = skill
        for profile in profiles:
            if profile.name in self.profiles:
                raise ValueError(f"duplicate profile {profile.name!r}")
            missing = [name for name in profile.default_tools if name not in tools]
            missing += [name for name in profile.default_skills if name not in self.skills]
            if missing:
                raise ValueError(f"profile {profile.name!r} names unknown defaults {missing}")
            self.profiles[profile.name] = profile

        self._tool_index = Retriever(
            {
                name: " ".join([name, spec.description, *spec.domain_tags])
                for name, spec in tools.items()
            },
            embedder,
        )
        self._skill_index = Retriever(
            {name: f"{name} {skill.summary}" for name, skill in self.skills.items()}, embedder
        )
        self._profile_index = Retriever(
            {name: f"{name} {profile.summary}" for name, profile in self.profiles.items()},
            embedder,
        )

    async def search(self, query: str, limit: int) -> Offer:
        """Return the best ``limit`` of each kind, in a stable order when everything fits."""

        async def pick(index: Retriever, names: Iterable[str]) -> tuple[list[str], list[str]]:
            everything = list(names)
            if not everything:
                return [], []
            ranked, matched = await index.rank(query)
            chosen = everything if len(everything) <= limit else ranked[:limit]
            return chosen, [name for name in matched if name in chosen]

        if len(self.tools) <= limit:
            tools = list(self.tools)
        else:
            tools, _ = await pick(self._tool_index, self.tools)
        skills, matched_skills = await pick(self._skill_index, self.skills)
        profiles, matched_profiles = await pick(self._profile_index, self.profiles)
        # Whatever is on offer has to be usable.
        skills = list(
            dict.fromkeys(
                [*skills, *(s for name in profiles for s in self.profiles[name].default_skills)]
            )
        )
        tools = list(
            dict.fromkeys(
                [
                    *tools,
                    *(tool for name in skills for tool in self.skills[name].required_tools),
                    *(tool for name in profiles for tool in self.profiles[name].default_tools),
                ]
            )
        )
        return Offer(tools, skills, profiles, matched_skills, matched_profiles)

    def profile_for(self, milestone: MilestoneState | None) -> AgentProfile | None:
        if milestone is None or milestone.spec.profile is None:
            return None
        return self.profiles[milestone.spec.profile]

    def expand(self, draft: PlanDraft) -> PlanDraft:
        """Add a profile's default tools and skills to its milestones, so the plan shows them."""
        draft = draft.model_copy(deep=True)
        for milestone in draft.milestones:
            profile = self.profiles.get(milestone.profile or "")
            if profile is None:
                continue
            milestone.skills = list(dict.fromkeys([*milestone.skills, *profile.default_skills]))
            needed = [
                tool for name in profile.default_skills for tool in self.skills[name].required_tools
            ]
            milestone.allowed_tools = list(
                dict.fromkeys([*milestone.allowed_tools, *profile.default_tools, *needed])
            )
        return draft

    def check_prices(self, config: HarnessConfig) -> None:
        """A cost limit would miss a model that only a profile names."""
        limits = (config.max_run_cost_usd, config.tenant_daily_cost_usd)
        if all(limit is None for limit in limits):
            return
        used = {model for profile in self.profiles.values() for model in profile.models}
        if unpriced := sorted(used - config.model_prices.keys()):
            raise ValueError(f"a cost limit needs model_prices for {', '.join(unpriced)}")
