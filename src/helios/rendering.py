"""Render tagged sections for agent prompts."""

import json
import re


def _keep_inside(tag: str, text: str) -> str:
    """Stop text from closing its own tag. ``<\\/`` is still valid inside a JSON string."""
    return re.sub(rf"<\s*/\s*(?={re.escape(tag)}\b)", r"<\\/", text, flags=re.IGNORECASE)


def block(tag: str, value: object) -> str:
    content = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return f"<{tag}>\n{_keep_inside(tag, content)}\n</{tag}>"


def untrusted(text: str) -> str:
    """Label text that came from outside. This helps a model; it is not a security boundary."""
    return block("untrusted", text)
