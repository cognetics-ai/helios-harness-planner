"""Remove credentials and personal identifiers from text that leaves the run."""

import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Literal

Category = Literal["credential", "financial", "email"]
ALL_CATEGORIES: tuple[Category, ...] = ("credential", "financial", "email")


@dataclass(frozen=True)
class Detector:
    """``group`` is the part to replace, so that a label such as ``password=`` stays readable."""

    name: str
    category: Category
    pattern: re.Pattern[str]
    group: int = 0
    accept: Callable[[str], bool] | None = None


def _luhn(value: str) -> bool:
    digits = [int(char) for char in value if char.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = sum(digits[-1::-2]) + sum(sum(divmod(digit * 2, 10)) for digit in digits[-2::-2])
    return total % 10 == 0


def _iban(value: str) -> bool:
    compact = value.replace(" ", "")
    if not 15 <= len(compact) <= 34:
        return False
    return int("".join(str(int(char, 36)) for char in compact[4:] + compact[:4])) % 97 == 1


# Every repetition is bounded, so that hostile text cannot make a pattern slow.
DEFAULT_DETECTORS: tuple[Detector, ...] = (
    Detector(
        "private_key",
        "credential",
        re.compile(
            r"-----BEGIN [A-Z ]{0,30}PRIVATE KEY-----[\s\S]{0,8192}?"
            r"(?:-----END [A-Z ]{0,30}PRIVATE KEY-----|\Z)"
        ),
    ),
    Detector("jwt", "credential", re.compile(r"\beyJ[\w-]{8,4096}\.[\w-]{8,4096}\.[\w-]{0,4096}")),
    Detector(
        "vendor_token",
        "credential",
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_-]{16,256}|gh[pousr]_\w{20,256}|github_pat_\w{20,256}"
            r"|xox[abeprs]-[\w-]{10,256}|A(?:KIA|SIA)[0-9A-Z]{16}|AIza[\w-]{35}|glpat-[\w-]{20,64})"
        ),
    ),
    Detector(
        "authorization",
        "credential",
        re.compile(r"(?i)\b(?:bearer|basic)\s{1,4}([A-Za-z0-9._~+/=-]{16,4096})"),
        group=1,
    ),
    Detector(
        "assignment",
        "credential",
        re.compile(
            r"(?i)(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?key|token)"
            r"[\"']?\s{0,4}[:=]\s{0,4}[\"']?([^\s\"',;&<>\[]{6,512})"
        ),
        group=1,
    ),
    Detector(
        "url_userinfo",
        "credential",
        re.compile(r"://[^/\s:@]{0,128}:([^/\s@]{1,256})@"),
        group=1,
    ),
    Detector(
        "card",
        "financial",
        re.compile(r"(?<![\w.-])[2-6](?:[ -]?\d){12,18}(?![\w-])"),
        accept=_luhn,
    ),
    Detector(
        "iban",
        "financial",
        re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b"),
        accept=_iban,
    ),
    Detector("us_ssn", "financial", re.compile(r"(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])")),
    Detector(
        "account_number",
        "financial",
        re.compile(
            r"(?i)\b(?:account|acct|routing|iban)(?:\s{1,3}(?:number|no\.?|num))?"
            r"\s{0,3}[:#=]?\s{0,3}(\d(?:[ -]?\d){5,19})(?!\w)"
        ),
        group=1,
    ),
    Detector(
        "email",
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}\b"),
    ),
)


class Redactor:
    def __init__(self, detectors: Sequence[Detector] = DEFAULT_DETECTORS) -> None:
        self._detectors = tuple(detectors)

    def __call__(self, text: str, categories: Collection[Category] = ALL_CATEGORIES) -> str:
        for detector in self._detectors:
            if detector.category in categories:
                text = detector.pattern.sub(partial(_replace, detector), text)
        return text


def _replace(detector: Detector, match: re.Match[str]) -> str:
    value = match.group(detector.group)
    if detector.accept is not None and not detector.accept(value):
        return match.group()
    start = match.start(detector.group) - match.start()
    whole = match.group()
    return f"{whole[:start]}[redacted:{detector.category}]{whole[start + len(value) :]}"


_active = Redactor()


def use_redactor(redactor: Redactor) -> None:
    """Replace the process-wide redactor, for example to add detectors for internal identifiers."""
    global _active
    _active = redactor


def redact(text: str, categories: Collection[Category] = ALL_CATEGORIES) -> str:
    return _active(text, categories)
