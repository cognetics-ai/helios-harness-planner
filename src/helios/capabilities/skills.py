"""Skills: instructions that a worker gets only when its milestone needs them."""

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Skill and profile names appear in prompts and in paths.
NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_MAX_BYTES = 200_000
_FRONT_MATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n(.*)\Z", re.DOTALL)


def _read(path: Path) -> str:
    with path.open("rb") as file:
        data = file.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError(f"{path} is larger than {_MAX_BYTES} bytes")
    return data.decode("utf-8")


@dataclass(frozen=True)
class SkillSpec:
    """The planner sees ``card()``. A worker with the skill sees ``read()`` and may open resources.

    Give the instructions as text, or ``path`` to a ``SKILL.md`` that is read when it is needed.
    """

    name: str
    summary: str
    instructions: str = ""
    path: Path | None = None
    resources: dict[str, Path] = field(default_factory=dict)
    required_tools: tuple[str, ...] = ()
    version: str = ""

    def __post_init__(self) -> None:
        if not NAME.fullmatch(self.name):
            raise ValueError(f"invalid skill name {self.name!r}")
        if not self.summary.strip():
            raise ValueError(f"skill {self.name!r} requires a summary")
        if bool(self.instructions.strip()) == (self.path is not None):
            raise ValueError(f"skill {self.name!r} requires either instructions or a path")

    def card(self) -> dict[str, object]:
        return {
            "name": self.name,
            "summary": self.summary,
            "required_tools": list(self.required_tools),
        }

    def read(self) -> str:
        if self.path is None:
            return self.instructions
        return split_front_matter(_read(self.path))[1]

    def read_resource(self, name: str) -> str:
        return _read(self.resources[name])


def split_front_matter(text: str) -> tuple[dict[str, object], str]:
    match = _FRONT_MATTER.match(text)
    if match is None:
        raise ValueError("a SKILL.md must start with YAML front matter between --- lines")
    header = yaml.safe_load(match[1])
    if not isinstance(header, dict):
        raise ValueError("the front matter must be a mapping")
    return header, match[2]


def load_skill(directory: Path) -> SkillSpec:
    """Load ``<directory>/SKILL.md``. Every other file below it is a resource."""
    path = directory / "SKILL.md"
    header, body = split_front_matter(_read(path))
    known = {"name", "description", "required_tools", "version"}
    if unknown := header.keys() - known:
        raise ValueError(f"{path}: unknown fields {', '.join(sorted(map(str, unknown)))}")
    if not body.strip():
        raise ValueError(f"{path}: the skill has no instructions")
    tools = header.get("required_tools") or []
    if not isinstance(tools, list) or not all(isinstance(tool, str) for tool in tools):
        raise ValueError(f"{path}: required_tools must be a list of names")
    root = directory.resolve()
    resources = {}
    for item in sorted(directory.rglob("*")):
        if item == path or not item.is_file():
            continue
        if not item.resolve().is_relative_to(root):
            raise ValueError(f"{item} links to a file outside the skill")
        resources[item.relative_to(directory).as_posix()] = item
    return SkillSpec(
        name=str(header.get("name") or directory.name),
        summary=str(header.get("description") or ""),
        path=path,
        resources=resources,
        required_tools=tuple(tools),
        version=str(header.get("version") or ""),
    )
