"""Render tagged sections for agent prompts."""

import json


def block(tag: str, value: object) -> str:
    content = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return f"<{tag}>\n{content}\n</{tag}>"
