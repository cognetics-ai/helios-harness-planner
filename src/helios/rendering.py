"""Render tagged sections for agent prompts."""

import json
import re
from collections.abc import Sequence

from helios.contracts import Clarification, HistoryEntry


def _keep_inside(tag: str, text: str) -> str:
    """Stop text from closing its own tag. ``<\\/`` is still valid inside a JSON string."""
    return re.sub(rf"<\s*/\s*(?={re.escape(tag)}\b)", r"<\\/", text, flags=re.IGNORECASE)


def block(tag: str, value: object) -> str:
    content = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return f"<{tag}>\n{_keep_inside(tag, content)}\n</{tag}>"


def untrusted(text: str) -> str:
    """Label text that came from outside. This helps a model; it is not a security boundary."""
    return block("untrusted", text)


def history_block(history: Sequence[HistoryEntry]) -> str:
    return block(
        "history",
        [
            {
                "goal": entry.goal[:1000],
                "answer": untrusted(entry.answer[:2000]) if entry.tainted else entry.answer[:2000],
            }
            for entry in history
        ],
    )


def clarifications(items: Sequence[Clarification]) -> list[str]:
    """Return a section with the user's answers, or nothing if there are none."""
    if not items:
        return []
    return [block("clarifications", [{"question": i.question, "answer": i.answer} for i in items])]
