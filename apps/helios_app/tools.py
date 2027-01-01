"""Offline example tools, one per effect. Usable after task T09. Replace them with your own."""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable

from helios.errors import ToolArgumentError
from helios.tools.execution import idempotency_key
from helios.tools.registry import Effect, ToolRegistry, ToolSpec

_FACTS = {
    "helios": "Helios splits planning from execution and verifies each milestone.",
    "react": "ReAct interleaves reasoning, actions and observations.",
}
_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_SENT: dict[str, str] = {}


async def lookup(topic: str) -> str:
    """Look up a short fact in a small built-in knowledge base.

    Args:
        topic: One word, for example "helios".
    """
    return _FACTS.get(topic.lower(), f"No entry for {topic!r}. Known: {sorted(_FACTS)}")


async def calculate(expression: str) -> float:
    """Evaluate arithmetic with + - * / and parentheses.

    Args:
        expression: For example "(2 + 3) * 4".
    """

    def value(node: ast.expr) -> float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)  # type: ignore[arg-type]
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        raise ToolArgumentError("only numbers, + - * / and parentheses are allowed")

    return value(ast.parse(expression, mode="eval").body)


async def send_message(to: str, body: str) -> str:
    """Send a message. This demo only records it in memory.

    Args:
        to: Recipient.
        body: Message text.
    """
    _SENT.setdefault(idempotency_key(), f"{to}: {body}")  # same key, same message: sent once
    return f"sent to {to}"


def demo_registry() -> ToolRegistry:
    return ToolRegistry(
        ToolSpec(lookup, Effect.READ),
        ToolSpec(calculate, Effect.READ, untrusted_output=False),
        ToolSpec(send_message, Effect.IRREVERSIBLE, idempotent=True, untrusted_output=False),
    )
