"""Domain tool definitions and their planner-facing catalogue."""

import json
import re
from collections.abc import Awaitable, Callable, Collection, Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from enum import StrEnum, auto
from hashlib import sha256
from inspect import getdoc, getsource, iscoroutinefunction, signature
from typing import Any, Literal, cast

from pydantic import TypeAdapter

# Every control tool. A domain tool with one of these names would shadow a harness exit.
_RESERVED_NAMES = frozenset(
    {
        "finish_task",
        "report_blocked",
        "write_artifact",
        "read_artifact",
        "ask_user",
        "record_decision",
    }
)
# What model providers accept as a function name.
_TOOL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{0,63}")
_URL_NAME = re.compile(r"(?:^|_)(?:url|uri|href|endpoint|webhook)s?(?:_|$)")


class Effect(StrEnum):
    READ = auto()
    WRITE = auto()
    IRREVERSIBLE = auto()


def _signature_schema(fn: Callable[..., Awaitable[Any]]) -> dict[str, Any]:
    # Pydantic reads a function as its arguments. The type stubs do not know that.
    return cast(dict[str, Any], cast(Any, TypeAdapter)(fn).json_schema())


@dataclass(frozen=True)
class ToolExample:
    args: dict[str, Any]
    note: str = ""


@dataclass(frozen=True)
class ToolSpec:
    fn: Callable[..., Awaitable[Any]]
    effect: Effect
    idempotent: bool = False
    untrusted_output: bool = True
    retries: int = 0
    # Return a reason to refuse the call, or None. Runs before approval and before the tool.
    validate_args: Callable[[dict[str, Any]], str | None] | None = None
    # Hosts that URL arguments may name: exact, or "*.example.com" for subdomains.
    allowed_hosts: tuple[str, ...] | None = None
    allow_free_url: bool = False
    # What a model and an owner need to know. Empty name, description and args_schema come from the
    # function itself.
    name: str = ""
    description: str = ""
    args_schema: dict[str, Any] | None = field(default=None, hash=False)
    when_not_to_use: str = ""
    examples: tuple[ToolExample, ...] = field(default=(), hash=False)
    cost_hint: Literal["", "low", "medium", "high"] = ""
    latency_hint: Literal["", "fast", "slow"] = ""
    domain_tags: tuple[str, ...] = ()
    owner: str = ""
    version: str = ""
    source: Literal["local", "mcp"] = "local"

    def __post_init__(self) -> None:
        # What cannot be read from the function stays empty, and the registry refuses it.
        name = getattr(self.fn, "__name__", "")
        object.__setattr__(self, "name", self.name or (name if isinstance(name, str) else ""))
        object.__setattr__(self, "description", self.description or getdoc(self.fn) or "")
        if self.args_schema is None:
            with suppress(Exception):
                object.__setattr__(self, "args_schema", _signature_schema(self.fn))


def is_url_name(name: str) -> bool:
    return _URL_NAME.search(re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()) is not None


def tool_version(spec: ToolSpec) -> str:
    """Identify what an approver saw. It changes when the tool's code or its policy changes.

    Helpers that the tool calls are not covered. Nothing short of a build id can cover those.
    """
    fn = spec.fn
    try:
        source = getsource(fn)
    except (OSError, TypeError):
        source = f"{signature(fn)}\n{getdoc(fn)}"
    policy = {
        "name": f"{fn.__module__}.{getattr(fn, '__qualname__', '')}",
        "source": source,
        "effect": spec.effect.value,
        "idempotent": spec.idempotent,
        "untrusted_output": spec.untrusted_output,
        "retries": spec.retries,
        "allowed_hosts": spec.allowed_hosts,
        "allow_free_url": spec.allow_free_url,
        "validate_args": getattr(spec.validate_args, "__qualname__", None),
        "tool": spec.name,
        "description": spec.description,
        "args_schema": spec.args_schema,
        "version": spec.version,
    }
    return sha256(json.dumps(policy, sort_keys=True).encode("utf-8")).hexdigest()


class ToolRegistry(Mapping[str, ToolSpec]):
    def __init__(self, *specs: ToolSpec) -> None:
        self._tools: dict[str, ToolSpec] = {}
        for spec in specs:
            name = spec.name
            if not name:
                raise ValueError("a tool function must have a name")
            if not _TOOL_NAME.fullmatch(name):
                raise ValueError(f"tool name {name!r} must be 1 to 64 letters, digits, _ or -")
            if name in _RESERVED_NAMES:
                raise ValueError(f"tool name {name!r} is reserved")
            if name in self._tools:
                raise ValueError(f"duplicate tool name {name!r}")
            if not spec.description.strip():
                raise ValueError(f"tool {name!r} requires a docstring or a description")
            if not iscoroutinefunction(spec.fn):
                raise ValueError(f"tool {name!r} must be an async function")
            if spec.args_schema is None:
                try:
                    _signature_schema(spec.fn)
                except Exception as exc:
                    raise ValueError(
                        f"tool {name!r} needs a typed signature or args_schema: {exc}"
                    ) from exc
            if spec.effect != Effect.READ and spec.idempotent is not True:
                # A remote tool cannot promise this. It always needs approval and runs once.
                if spec.source == "local":
                    raise ValueError(f"tool {name!r} with effect {spec.effect} must be idempotent")
                if spec.retries:
                    raise ValueError(f"tool {name!r} is not idempotent, so retries must be 0")
            urls = [
                item for item in (spec.args_schema or {}).get("properties", {}) if is_url_name(item)
            ]
            if (
                urls
                and spec.effect == Effect.READ
                and spec.allowed_hosts is None
                and not spec.allow_free_url
            ):
                raise ValueError(
                    f"read tool {name!r} takes a URL ({', '.join(urls)}) and could send data to "
                    "any host. Set allowed_hosts, or allow_free_url=True to accept the risk"
                )
            self._tools[name] = spec

    def __getitem__(self, name: str) -> ToolSpec:
        return self._tools[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._tools)

    def __len__(self) -> int:
        return len(self._tools)

    def catalog(self, names: Collection[str] | None = None) -> list[dict[str, str]]:
        """Describe the tools to a planner. Optional fields appear only when they are set."""
        entries = []
        for name, spec in self._tools.items():
            if names is not None and name not in names:
                continue
            entry = {
                "name": name,
                "effect": spec.effect.value,
                "description": spec.description.strip().partition("\n")[0][:300],
            }
            hints = {
                "when_not_to_use": spec.when_not_to_use,
                "cost": spec.cost_hint,
                "latency": spec.latency_hint,
            }
            entry.update({key: value for key, value in hints.items() if value})
            entries.append(entry)
        return entries
