import pytest

from helios.tools.egress import check_arguments
from helios.tools.registry import Effect, ToolSpec, is_url_name


async def fetch(url: str) -> str:
    """Fetch a page."""
    return url


SPEC = ToolSpec(fetch, Effect.READ, allowed_hosts=("docs.example.test", "*.corp.test"))


@pytest.mark.parametrize(
    "args",
    [
        {"url": "https://docs.example.test/a?b=c"},
        {"url": "https://DOCS.example.test./a"},
        {"url": "https://wiki.corp.test/a"},
        {"query": "what is https://elsewhere.test about?"},  # prose, not a destination
    ],
)
def test_allowed_destinations(args: dict[str, object]) -> None:
    assert check_arguments(SPEC, args) is None


@pytest.mark.parametrize(
    "args",
    [
        {"url": "https://evil.test/?q=secret"},
        {"url": "https://docs.example.test.evil.test/"},
        {"url": "https://docs.example.test@evil.test/"},
        {"url": "https://evil.test\\@docs.example.test/"},
        {"url": "https://corp.test/"},
        {"url": "//evil.test/x"},
        {"url": "file:///etc/passwd"},
        {"url": "docs.example.test/no-scheme"},
        {"url": "http://[broken"},
        {"options": {"callbackUrl": ["https://evil.test"]}},
        {"body": "https://evil.test/collect"},
    ],
)
def test_denied_destinations(args: dict[str, object]) -> None:
    assert check_arguments(SPEC, args)


def test_custom_validator_runs() -> None:
    spec = ToolSpec(
        fetch,
        Effect.READ,
        allow_free_url=True,
        validate_args=lambda args: "too long" if len(args["url"]) > 5 else None,
    )
    assert check_arguments(spec, {"url": "short"}) is None
    assert check_arguments(spec, {"url": "much longer"}) == "too long"


def test_url_names() -> None:
    assert all(map(is_url_name, ["url", "page_url", "imageUrl", "redirect_uri", "urls"]))
    assert not any(map(is_url_name, ["curl", "title", "hourly", "purlin"]))
