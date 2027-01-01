"""Domain tool definitions and their planner-facing catalogue."""

from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum, auto
from inspect import getdoc, iscoroutinefunction
from typing import Any

# Every control tool. A domain tool with one of these names would shadow a harness exit.
_RESERVED_NAMES = frozenset({"finish_task", "report_blocked", "write_artifact", "read_artifact"})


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
