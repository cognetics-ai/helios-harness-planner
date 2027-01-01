"""Agent profiles: a role for a worker, with its own instruction, models and defaults."""

from pydantic import BaseModel, ConfigDict, Field


class AgentProfile(BaseModel):
    """``instruction`` is added to the harness contract for workers. It never replaces it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    summary: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    # Indexed by attempt, like ``worker_models``. Empty means the router decides.
    models: tuple[str, ...] = ()
    default_tools: tuple[str, ...] = ()
    default_skills: tuple[str, ...] = ()
    max_iterations: int | None = Field(default=None, ge=1, le=25)

    def card(self) -> dict[str, object]:
        return {
            "name": self.name,
            "summary": self.summary,
            "default_tools": list(self.default_tools),
            "default_skills": list(self.default_skills),
        }
