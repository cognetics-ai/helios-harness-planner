import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from apps.helios_app.tools import demo_registry

from helios.app import build_app
from helios.capabilities.catalog import Capabilities
from helios.capabilities.manifest import load_manifest, open_capabilities
from helios.capabilities.mcp import McpServer, McpToolPolicy, open_mcp
from helios.capabilities.profiles import AgentProfile
from helios.capabilities.retriever import Retriever, words
from helios.capabilities.skills import SkillSpec, load_skill
from helios.capabilities.tools import Effect, ToolExample, ToolRegistry, ToolSpec, tool_version
from helios.config import HarnessConfig, ModelPrice
from helios.contracts import PlanDraft
from helios.planning import PlanInvalid, validate_plan
from helios.tools.governed import describe_tool
from tests.e2e.test_success import _milestone

_SERVER = str(Path(__file__).resolve().parents[1] / "support" / "mcp_server.py")


async def search(query: str, limit: int = 5) -> str:
    """Search the handbook.

    Args:
        query: Words to look for.
    """
    return query


async def send(to: str) -> str:
    """Send a letter."""
    return to


async def _remote(**kwargs: Any) -> str:
    return "done"


def _tools(**fields: Any) -> ToolRegistry:
    return ToolRegistry(
        ToolSpec(search, Effect.READ, **fields), ToolSpec(send, Effect.WRITE, idempotent=True)
    )


# Tools


def test_metadata_comes_from_the_function_unless_given() -> None:
    spec = ToolSpec(search, Effect.READ)
    assert spec.name == "search" and spec.description.startswith("Search the handbook.")
    assert spec.args_schema is not None
    assert set(spec.args_schema["properties"]) == {"query", "limit"}
    assert spec.args_schema["required"] == ["query"]

    named = ToolSpec(
        _remote, Effect.READ, name="find", description="Find it.", args_schema={"type": "object"}
    )
    assert ToolRegistry(named)["find"] is named
    assert hash(named) == hash(named)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"name": "has space"}, "must be 1 to 64"),
        ({"name": "record_decision"}, "reserved"),
        ({"description": " "}, "requires a docstring"),
    ],
)
def test_incomplete_tools_are_refused(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ToolRegistry(ToolSpec(search, Effect.READ, **fields))


def test_a_tool_needs_a_schema() -> None:
    class Opaque:
        pass

    async def odd(value: Opaque) -> str:
        """Take something no model could send."""
        return ""

    with pytest.raises(ValueError, match="typed signature or args_schema"):
        ToolRegistry(ToolSpec(odd, Effect.READ))


def test_only_remote_writes_may_be_unsafe_to_repeat() -> None:
    remote: dict[str, Any] = {"name": "x", "description": "X.", "args_schema": {}, "source": "mcp"}
    ToolRegistry(ToolSpec(_remote, Effect.WRITE, **remote))
    with pytest.raises(ValueError, match="retries must be 0"):
        ToolRegistry(ToolSpec(_remote, Effect.WRITE, retries=1, **remote))
    with pytest.raises(ValueError, match="must be idempotent"):
        ToolRegistry(ToolSpec(send, Effect.WRITE))
    schema = {"properties": {"url": {"type": "string"}}}
    with pytest.raises(ValueError, match="takes a URL"):
        ToolRegistry(ToolSpec(_remote, Effect.READ, **{**remote, "args_schema": schema}))


def test_hints_reach_the_models() -> None:
    tools = _tools(
        when_not_to_use="the answer is in the brief",
        cost_hint="low",
        latency_hint="slow",
        examples=(ToolExample({"query": "leave"}, "one topic"), ToolExample({"query": "pay"})),
    )
    (first, second) = tools.catalog()
    assert first["when_not_to_use"] == "the answer is in the brief"
    assert (first["cost"], first["latency"]) == ("low", "slow")
    assert set(second) == {"name", "effect", "description"}
    assert [entry["name"] for entry in tools.catalog(["send"])] == ["send"]
    text = describe_tool(tools["search"])
    assert "Do not use it when: the answer" in text
    assert 'Example: {"query": "leave"} (one topic)' in text and '{"query": "pay"}' in text


def test_version_covers_what_the_model_was_told() -> None:
    base = tool_version(ToolSpec(search, Effect.READ))
    for fields in ({"description": "Other."}, {"version": "2"}, {"args_schema": {}}):
        assert tool_version(ToolSpec(search, Effect.READ, **fields)) != base  # type: ignore[arg-type]
    assert tool_version(ToolSpec(search, Effect.READ, owner="hr")) == base


# Skills


def _write_skill(directory: Path, name: str = "letters", header: str | None = None) -> Path:
    folder = directory / "skills" / name
    (folder / "examples").mkdir(parents=True)
    header = header if header is not None else "description: Write letters\nrequired_tools: [send]"
    (folder / "SKILL.md").write_text(f"---\n{header}\n---\nBe formal.\n")
    (folder / "examples" / "one.txt").write_text("Dear Alice")
    return folder


def test_skill_is_loaded_lazily(tmp_path: Path) -> None:
    folder = _write_skill(tmp_path)
    skill = load_skill(folder)
    assert (skill.name, skill.required_tools) == ("letters", ("send",))
    assert "formal" not in str(skill.card())
    (folder / "SKILL.md").write_text("---\ndescription: x\n---\nBe brief.\n")
    assert skill.read().strip() == "Be brief."
    assert list(skill.resources) == ["examples/one.txt"]
    assert skill.read_resource("examples/one.txt") == "Dear Alice"


@pytest.mark.parametrize(
    ("header", "message"),
    [
        ("description: x\neffect: read", "unknown fields effect"),
        ("name: letters", "requires a summary"),
        ("description: x\nname: Not Valid", "invalid skill name"),
        ("description: x\nrequired_tools: send", "must be a list"),
        ("- x", "must be a mapping"),
    ],
)
def test_bad_skills_are_refused(tmp_path: Path, header: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_skill(_write_skill(tmp_path, header=header))


def test_skill_files_are_checked(tmp_path: Path) -> None:
    folder = _write_skill(tmp_path)
    (tmp_path / "secret.txt").write_text("secret")
    (folder / "link.txt").symlink_to(tmp_path / "secret.txt")
    with pytest.raises(ValueError, match="outside the skill"):
        load_skill(folder)
    (folder / "link.txt").unlink()
    (folder / "SKILL.md").write_text("no front matter")
    with pytest.raises(ValueError, match="front matter"):
        load_skill(folder)
    (folder / "SKILL.md").write_text("---\ndescription: x\n---\n \n")
    with pytest.raises(ValueError, match="no instructions"):
        load_skill(folder)
    (folder / "SKILL.md").write_text("---\ndescription: x\n---\n" + "x" * 200_001)
    with pytest.raises(ValueError, match="larger than"):
        load_skill(folder)
    with pytest.raises(ValueError, match="either instructions or a path"):
        SkillSpec("x", "X")


# Catalogue


def test_references_are_checked() -> None:
    skill = SkillSpec("letters", "Write letters", "Be formal.", required_tools=("send",))
    clerk = AgentProfile(name="clerk", summary="Writes", instruction="You are a clerk.")
    for arguments, message in (
        ({"skills": [SkillSpec("x", "X", "X", required_tools=("none",))]}, "unknown tools"),
        ({"skills": [skill, skill]}, "duplicate skill"),
        ({"profiles": [clerk, clerk]}, "duplicate profile"),
        (
            {"profiles": [clerk.model_copy(update={"default_skills": ("letters",)})]},
            "unknown defaults",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            Capabilities(_tools(), **arguments)  # type: ignore[arg-type]


def test_profile_defaults_are_written_into_the_plan() -> None:
    skill = SkillSpec("letters", "Write letters", "Be formal.", required_tools=("send",))
    clerk = AgentProfile(
        name="clerk",
        summary="Writes",
        instruction="You are a clerk.",
        default_tools=("search",),
        default_skills=("letters",),
    )
    capabilities = Capabilities(_tools(), skills=[skill], profiles=[clerk])
    spec = _milestone("m1")
    spec.profile = "clerk"
    draft = PlanDraft(direct_answer=None, assumptions=[], milestones=[spec, _milestone("m2")])
    first, second = capabilities.expand(draft).milestones
    assert first.allowed_tools == ["search", "send"] and first.skills == ["letters"]
    assert second.allowed_tools == [] and draft.milestones[0].allowed_tools == []


def test_plan_validation_covers_profiles_and_skills() -> None:
    spec = _milestone("m1")
    spec.profile, spec.skills = "ghost", ["letters", "none"]
    draft = PlanDraft(direct_answer=None, assumptions=[], milestones=[spec])
    with pytest.raises(PlanInvalid) as error:
        validate_plan(draft, tools=_tools(), max_milestones=3, skills={"letters": ["send"]})
    assert "unknown profile 'ghost'" in str(error.value)
    assert "unknown skill 'none'" in str(error.value)
    assert "allowed_tools must include send" in str(error.value)


def test_old_saved_milestones_still_load() -> None:
    saved = _milestone("m1").model_dump(exclude={"profile", "skills"})
    loaded = type(_milestone("m1")).model_validate(saved)
    assert loaded.profile is None and loaded.skills == []


def test_cost_limits_need_prices_for_profile_models() -> None:
    price = ModelPrice(input=1, output=1)
    config = HarnessConfig(
        model_prices={name: price for name in HarnessConfig().models()}, max_run_cost_usd=1
    )
    clerk = AgentProfile(name="clerk", summary="s", instruction="i", models=("other/model",))
    capabilities = Capabilities(_tools(), profiles=[clerk])
    with pytest.raises(ValueError, match="other/model"):
        build_app(capabilities=capabilities, config=config)
    build_app(capabilities=capabilities, config=HarnessConfig())
    for arguments in ({}, {"registry": _tools(), "capabilities": capabilities}):
        with pytest.raises(ValueError, match="either registry or capabilities"):
            build_app(**arguments)  # type: ignore[arg-type]


# Retrieval


def test_words_are_normalized() -> None:
    assert words("The searchPolicies tool, searching!") == ["search", "policy", "tool", "search"]


async def test_keyword_ranking() -> None:
    index = Retriever(
        {"pay": "Look up salary and pay", "leave": "Look up holidays", "code": "Run a program"}
    )
    ranked, matched = await index.rank("How many holidays do I have?")
    assert ranked[0] == "leave" and matched == ["leave"]
    ranked, matched = await index.rank("zzz")
    assert len(ranked) == 3 and matched == []


class _Embedder:
    def __init__(self, broken: bool = False) -> None:
        self.calls = 0
        self.broken = broken

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        if self.broken:
            raise ConnectionError("down")
        return [[1.0, 0.0] if "vacation" in t or "holidays" in t else [0.0, 1.0] for t in texts]


async def test_embeddings_find_what_words_miss() -> None:
    documents = {"pay": "Look up salary", "leave": "Look up holidays"}
    embedder = _Embedder()
    index = Retriever(documents, embedder)
    assert (await index.rank("vacation"))[0][0] == "leave"
    await index.rank("vacation")
    assert embedder.calls == 3, "documents are embedded once"
    assert (await Retriever(documents, _Embedder(broken=True)).rank("salary"))[0][0] == "pay"


async def test_offers_are_limited_and_usable() -> None:
    def tool(name: str) -> ToolSpec:
        return ToolSpec(
            _remote, Effect.READ, name=name, description=f"Handle {name}.", args_schema={}
        )

    capabilities = Capabilities(
        ToolRegistry(*map(tool, ("invoices", "holidays", "stamps", "weather"))),
        skills=[
            SkillSpec("letters", "Write letters", "Be formal.", required_tools=("stamps",)),
            SkillSpec("charts", "Draw charts", "Label axes."),
        ],
    )
    offer = await capabilities.search("Write a letter about holidays", 1)
    assert offer.skills == offer.matched_skills == ["letters"]
    assert offer.tools == ["holidays", "stamps"], "a skill brings its tools"
    everything = await capabilities.search("zzz", 4)
    assert everything.tools == list(capabilities.tools) and everything.matched_skills == []


# Manifest


def _write_manifest(directory: Path) -> None:
    _write_skill(directory)
    (directory / "profiles").mkdir()
    (directory / "profiles" / "clerk.yaml").write_text(
        "name: clerk\nsummary: Writes letters\ninstruction: You are a clerk.\n"
        "default_skills: [letters]\nmax_iterations: 3\n"
    )
    (directory / "tools.yaml").write_text(
        "search:\n  when_not_to_use: the brief has the answer\n"
        "  examples:\n    - args: {query: leave}\n      note: one topic\n"
    )


async def test_directory_is_loaded(tmp_path: Path) -> None:
    _write_manifest(tmp_path)
    async with open_capabilities(_tools(), tmp_path) as capabilities:
        assert list(capabilities.skills) == ["letters"]
        assert capabilities.profiles["clerk"].max_iterations == 3
        search_spec = capabilities.tools["search"]
        assert search_spec.when_not_to_use == "the brief has the answer"
        assert search_spec.examples == (ToolExample({"query": "leave"}, "one topic"),)
        assert search_spec.effect == Effect.READ
    async with open_capabilities(_tools(), None) as capabilities:
        assert not capabilities.skills and len(capabilities.tools) == 2


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("tools.yaml", "ghost: {owner: x}", "unknown tools"),
        ("tools.yaml", "send: {effect: read}", "effect"),
        ("profiles/x.yaml", "name: X", "name"),
        ("mcp.yaml", "- {name: demo}", "either command or url"),
        ("mcp.yaml", "- {name: demo, url: 'https://x', headers: {A: '${NOPE}'}}", "NOPE is not"),
    ],
)
async def test_bad_files_stop_the_start(
    tmp_path: Path, name: str, content: str, message: str
) -> None:
    (tmp_path / "profiles").mkdir()
    (tmp_path / name).write_text(content)
    with pytest.raises(ValueError, match=message):
        async with open_capabilities(_tools(), tmp_path):
            pass


def test_secrets_come_from_the_environment(tmp_path: Path) -> None:
    (tmp_path / "mcp.yaml").write_text(
        "- name: demo\n  url: https://example.com/mcp\n"
        "  headers: {Authorization: 'Bearer ${KEY}'}\n"
    )
    (server,) = load_manifest(tmp_path, {"KEY": "s3cret"}).servers
    assert server.headers == {"Authorization": "Bearer s3cret"}
    assert "s3cret" not in repr(server)
    with pytest.raises(ValueError, match="does not exist"):
        load_manifest(tmp_path / "none")


# MCP


def _server(**fields: Any) -> McpServer:
    return McpServer(name="demo", command=sys.executable, args=(_SERVER,), **fields)


async def test_remote_tools_get_safe_defaults(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    server = _server(
        env={"DEMO_USER": "alice"},
        tools={"add": McpToolPolicy(effect=Effect.READ, description="Sum.", cost_hint="low")},
    )
    async with open_mcp([server]) as specs:
        tools = ToolRegistry(*specs)
        assert set(tools) == {"demo_add", "demo_fail", "demo_append"}
        add, append = tools["demo_add"], tools["demo_append"]
        assert (add.effect, add.description, add.cost_hint) == (Effect.READ, "Sum.", "low")
        assert append.effect == Effect.IRREVERSIBLE
        assert (append.idempotent, append.untrusted_output, append.retries) == (False, True, 0)
        assert append.source == "mcp" and append.description == "Append a line to a file."
        assert await add.fn(a=1, b=2) == {"result": 3}
        path = tmp_path / "out.txt"
        assert await append.fn(path=str(path), line="x") == {"result": "appended for alice"}
        assert path.read_text() == "x\n"
        with pytest.raises(RuntimeError, match="'fail' failed"):
            await tools["demo_fail"].fn(reason="x")


async def test_remote_tools_can_be_left_out() -> None:
    pytest.importorskip("mcp")
    read = McpToolPolicy(effect=Effect.READ)
    async with open_mcp([_server(tools={"add": read}, include_undeclared=False)]) as specs:
        assert [spec.name for spec in specs] == ["demo_add"]
    with pytest.raises(ValueError, match="has no tools"):
        async with open_mcp([_server(tools={"typo": read})]):
            pass


async def test_mcp_needs_its_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "mcp", None)
    with pytest.raises(RuntimeError, match=r"helios-harness\[mcp\]"):
        async with open_mcp([_server()]):
            pass


async def test_example_directory_matches_the_demo_tools() -> None:
    directory = Path(__file__).resolve().parents[2] / "apps" / "helios_app" / "capabilities"
    async with open_capabilities(demo_registry(), directory) as capabilities:
        assert set(capabilities.profiles) == {"researcher"}
        assert capabilities.tools["lookup"].examples
