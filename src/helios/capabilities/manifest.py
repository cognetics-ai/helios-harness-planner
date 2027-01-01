"""Load skills, profiles, MCP servers and tool notes from a directory.

::

    tools.yaml              notes on tools that are registered in Python
    profiles/<name>.yaml    one AgentProfile
    skills/<name>/SKILL.md  one skill, with its resources beside it
    mcp.yaml                MCP servers and the policy for their tools
"""

import os
import re
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, TypeAdapter

from helios.capabilities.catalog import Capabilities
from helios.capabilities.mcp import McpServer, open_mcp
from helios.capabilities.profiles import AgentProfile
from helios.capabilities.retriever import Embedder
from helios.capabilities.skills import SkillSpec, load_skill
from helios.capabilities.tools import ToolExample, ToolRegistry

_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ToolNotes(BaseModel):
    """What a file may say about a local tool. Effects and limits stay in code, under review."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str = ""
    when_not_to_use: str = ""
    examples: tuple[ToolExample, ...] = ()
    cost_hint: Literal["", "low", "medium", "high"] = ""
    latency_hint: Literal["", "fast", "slow"] = ""
    domain_tags: tuple[str, ...] = ()
    owner: str = ""
    version: str = ""


@dataclass(frozen=True)
class Manifest:
    notes: Mapping[str, ToolNotes]
    skills: tuple[SkillSpec, ...]
    profiles: tuple[AgentProfile, ...]
    servers: tuple[McpServer, ...]


def _fill(value: Any, environ: Mapping[str, str]) -> Any:
    """Replace ``${NAME}`` with an environment variable, so that no secret is in the file."""
    if isinstance(value, str):

        def lookup(match: re.Match[str]) -> str:
            if match[1] not in environ:
                raise ValueError(f"environment variable {match[1]} is not set")
            return environ[match[1]]

        return _VARIABLE.sub(lookup, value)
    if isinstance(value, dict):
        return {key: _fill(item, environ) for key, item in value.items()}
    if isinstance(value, list):
        return [_fill(item, environ) for item in value]
    return value


def _yaml(path: Path, default: object) -> Any:
    if not path.is_file():
        return default
    return yaml.safe_load(path.read_text(encoding="utf-8")) or default


def load_manifest(directory: Path, environ: Mapping[str, str] | None = None) -> Manifest:
    if not directory.is_dir():
        raise ValueError(f"capabilities directory {str(directory)!r} does not exist")
    environ = os.environ if environ is None else environ
    return Manifest(
        notes=TypeAdapter(dict[str, ToolNotes]).validate_python(
            _yaml(directory / "tools.yaml", {})
        ),
        skills=tuple(load_skill(p.parent) for p in sorted(directory.glob("skills/*/SKILL.md"))),
        profiles=tuple(
            AgentProfile.model_validate(_yaml(path, {}))
            for path in sorted(directory.glob("profiles/*.yaml"))
        ),
        servers=TypeAdapter(tuple[McpServer, ...]).validate_python(
            _fill(_yaml(directory / "mcp.yaml", []), environ)
        ),
    )


@asynccontextmanager
async def open_capabilities(
    registry: ToolRegistry, directory: str | Path | None, *, embedder: Embedder | None = None
) -> AsyncIterator[Capabilities]:
    """Combine Python tools with a directory. MCP connections stay open inside the context."""
    if directory is None:
        yield Capabilities(registry, embedder=embedder)
        return
    manifest = load_manifest(Path(directory))
    if unknown := manifest.notes.keys() - registry.keys():
        raise ValueError(f"tools.yaml describes unknown tools {sorted(unknown)}")
    local = []
    for name, spec in registry.items():
        notes = manifest.notes.get(name)
        changes = notes.model_dump(exclude_unset=True) if notes is not None else {}
        if notes is not None and "examples" in changes:
            changes["examples"] = notes.examples
        local.append(replace(spec, **changes))
    async with open_mcp(manifest.servers) as remote:
        yield Capabilities(
            ToolRegistry(*local, *remote),
            skills=manifest.skills,
            profiles=manifest.profiles,
            embedder=embedder,
        )
