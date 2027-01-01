"""Domain tool definitions and their planner-facing catalogue."""

import json
import re
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum, auto
from hashlib import sha256
from inspect import getdoc, getsource, iscoroutinefunction, signature
from typing import Any

# Every control tool. A domain tool with one of these names would shadow a harness exit.
_RESERVED_NAMES = frozenset(
    {"finish_task", "report_blocked", "write_artifact", "read_artifact", "ask_user"}
)
_URL_NAME = re.compile(r"(?:^|_)(?:url|uri|href|endpoint|webhook)s?(?:_|$)")


class Effect(StrEnum):
    READ = auto()
    WRITE = auto()
    IRREVERSIBLE = auto()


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
    }
    return sha256(json.dumps(policy, sort_keys=True).encode("utf-8")).hexdigest()


class ToolRegistry(Mapping[str, ToolSpec]):
    def __init__(self, *specs: ToolSpec) -> None:
        self._tools: dict[str, ToolSpec] = {}
        for spec in specs:
            name = getattr(spec.fn, "__name__", None)
            if not isinstance(name, str) or not name:
                raise ValueError("a tool function must have a name")
            if name in _RESERVED_NAMES:
                raise ValueError(f"tool name {name!r} is reserved")
            if name in self._tools:
                raise ValueError(f"duplicate tool name {name!r}")
            if not getdoc(spec.fn):
                raise ValueError(f"tool {name!r} requires a docstring")
            if not iscoroutinefunction(spec.fn):
                raise ValueError(f"tool {name!r} must be an async function")
            if spec.effect in (Effect.WRITE, Effect.IRREVERSIBLE) and spec.idempotent is not True:
                raise ValueError(f"tool {name!r} with effect {spec.effect} must be idempotent")
            urls = [item for item in signature(spec.fn).parameters if is_url_name(item)]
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

    def catalog(self) -> list[dict[str, str]]:
        return [
            {
                "name": name,
                "effect": spec.effect.value,
                "description": (getdoc(spec.fn) or "").partition("\n")[0],
            }
            for name, spec in self._tools.items()
        ]
