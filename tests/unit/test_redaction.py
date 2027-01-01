import re
import time

import pytest

from helios.redaction import Detector, Redactor, redact, use_redactor


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("key sk-proj-abcdefghijklmnop1234 failed", "sk-proj-abcdefghijklmnop1234"),
        ("AKIAIOSFODNN7EXAMPLE rejected", "AKIAIOSFODNN7EXAMPLE"),
        ("Authorization: Bearer abcdefghijklmnop.qrst", "abcdefghijklmnop.qrst"),
        ("token eyJhbGciOiJI.eyJzdWIiOiIx.c2lnbmF0", "eyJzdWIiOiIx"),
        ('{"password": "hunter2hunter2"}', "hunter2hunter2"),
        ("postgresql://app:s3cret@db.internal/x", "s3cret"),
        ("-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY-----", "MIIabc"),
        ("card 4111 1111 1111 1111 declined", "4111 1111 1111 1111"),
        ("pay DE89 3704 0044 0532 0130 00 now", "3704 0044"),
        ("account number: 12345678", "12345678"),
        ("ssn 078-05-1120", "078-05-1120"),
        ("mail alice@example.test today", "alice@example.test"),
    ],
)
def test_sensitive_values_are_removed(text: str, secret: str) -> None:
    cleaned = redact(text)
    assert secret not in cleaned
    assert "[redacted:" in cleaned


@pytest.mark.parametrize(
    "text",
    [
        "run 4111111111111112 is not a card",  # fails the Luhn check
        "sha 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
        "Revenue was 1,234,567 in 2026 and 42 tokens were used",
        "TimeoutError: read timed out after 30 seconds",
    ],
)
def test_ordinary_text_is_untouched(text: str) -> None:
    assert redact(text) == text


def test_categories_are_selectable() -> None:
    text = "alice@example.test paid with 4111111111111111"
    assert redact(text, ("financial",)) == "alice@example.test paid with [redacted:financial]"


def test_custom_detectors_can_be_added() -> None:
    badge = Detector("badge", "financial", re.compile(r"\bEMP-\d{6}\b"))
    try:
        use_redactor(Redactor([badge]))
        assert redact("EMP-123456 called") == "[redacted:financial] called"
    finally:
        use_redactor(Redactor())


@pytest.mark.parametrize(
    "hostile", ["a" * 50_000, "1 " * 25_000, "token=" * 10_000, "eyJ" * 20_000]
)
def test_hostile_text_stays_fast(hostile: str) -> None:
    started = time.perf_counter()
    redact(hostile)
    assert time.perf_counter() - started < 2
