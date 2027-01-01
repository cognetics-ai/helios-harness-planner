"""Check where a tool call would send its data."""

import re
from collections.abc import Iterator, Mapping
from urllib.parse import urlsplit

from helios.tools.registry import ToolSpec, is_url_name

_URL_VALUE = re.compile(r"\s*[A-Za-z][A-Za-z0-9+.-]{0,20}:\s*[/\\]{1,}|\s*[/\\]{2}")
# Parsers disagree about these characters, so a URL that contains one may go somewhere else.
_AMBIGUOUS = re.compile(r"[\s\\\x00-\x1f\x7f]")


def _urls(name: str, value: object, named: bool = False) -> Iterator[tuple[str, str]]:
    named = named or is_url_name(name)
    if isinstance(value, str):
        if named or _URL_VALUE.match(value):
            yield name, value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _urls(str(key), item, named)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _urls(name, item, named)


def _host_allowed(host: str, allowed: tuple[str, ...]) -> bool:
    for entry in allowed:
        pattern = entry.lower()
        if pattern.startswith("*."):
            if host.endswith(pattern[1:]) and host != pattern[2:]:
                return True
        elif host == pattern:
            return True
    return False


def _url_problem(url: str, allowed: tuple[str, ...]) -> str | None:
    if _AMBIGUOUS.search(url):
        return "contains characters that make its destination ambiguous"
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").rstrip(".").lower()
        _ = parts.port
    except ValueError:
        return "is not a valid URL"
    if parts.scheme not in ("http", "https") or not host:
        return "must be an absolute http or https URL"
    if parts.username is not None or parts.password is not None:
        return "must not contain credentials"
    if not _host_allowed(host, allowed):
        return f"names host {host!r}, which this tool may not contact"
    return None


def check_arguments(spec: ToolSpec, args: dict[str, object]) -> str | None:
    """Return why the call must not run, or ``None``."""
    if spec.allowed_hosts is not None:
        for name, value in args.items():
            for label, url in _urls(name, value):
                if problem := _url_problem(url, spec.allowed_hosts):
                    return f"argument {label!r} {problem}"
    if spec.validate_args is not None:
        return spec.validate_args(args)
    return None
