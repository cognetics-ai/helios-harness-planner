import asyncio
from hashlib import sha256

import pytest

from helios.errors import ToolArgumentError
from helios.tools.execution import action_id, args_sha256, execute, idempotency_key
from helios.tools.registry import Effect, ToolRegistry, ToolSpec


async def read_report() -> str:
    """Read the report.

    Return the full report text.
    """
    return "report"


async def write_report() -> None:
    """Write the report."""


async def finish_task() -> None:
    """Use a reserved control tool name."""


async def read_artifact() -> None:
    """Use a reserved artifact tool name."""


async def undocumented() -> None:
    pass


def sync_report() -> str:
    """Read the report synchronously."""
    return "report"


@pytest.fixture(autouse=True)
def backoffs(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    return delays


@pytest.mark.parametrize(
    ("specs", "error"),
    [
        pytest.param((ToolSpec(finish_task, Effect.READ),), "reserved", id="reserved-finish-task"),
        pytest.param(
            (ToolSpec(read_artifact, Effect.READ),), "reserved", id="reserved-read-artifact"
        ),
        pytest.param(
            (ToolSpec(read_report, Effect.READ), ToolSpec(read_report, Effect.READ)),
            "duplicate",
            id="duplicate",
        ),
        pytest.param((ToolSpec(undocumented, Effect.READ),), "docstring", id="no-docstring"),
        pytest.param((ToolSpec(sync_report, Effect.READ),), "async", id="sync-function"),
        pytest.param((ToolSpec(write_report, Effect.WRITE),), "idempotent", id="write"),
        pytest.param(
            (ToolSpec(write_report, Effect.IRREVERSIBLE),), "idempotent", id="irreversible"
        ),
    ],
)
def test_registry_rejects_bad_tools(specs: tuple[ToolSpec, ...], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        ToolRegistry(*specs)


def test_catalog_lists_effect_and_first_line() -> None:
    read = ToolSpec(read_report, Effect.READ)
    write = ToolSpec(write_report, Effect.WRITE, idempotent=True)
    registry = ToolRegistry(read, write)

    assert registry["read_report"] is read
    assert "write_report" in registry
    assert registry.catalog() == [
        {"name": "read_report", "effect": "read", "description": "Read the report."},
        {"name": "write_report", "effect": "write", "description": "Write the report."},
    ]


def test_action_id_is_stable_and_argument_sensitive() -> None:
    arguments = {"count": 3, "options": {"sort": True, "limit": 5}}
    reordered = {"options": {"limit": 5, "sort": True}, "count": 3}
    changed = {"count": 3, "options": {"sort": False, "limit": 5}}
    expected = sha256(b'{"count":3,"options":{"limit":5,"sort":true}}').hexdigest()

    assert args_sha256(arguments) == args_sha256(reordered) == expected
    assert args_sha256(changed) != expected
    key = action_id("run1", "m1", "read_report", arguments)
    assert len(key) == 32
    int(key, 16)
    assert key == action_id("run1", "m1", "read_report", reordered)
    assert key != action_id("run1", "m1", "read_report", changed)
    assert key != action_id("run1", "m1", "read_report", {**arguments, "count": 4})
    assert key != action_id("run2", "m1", "read_report", arguments)
    assert key != action_id("run1", "m2", "read_report", arguments)
    assert key != action_id("run1", "m1", "write_report", arguments)


async def test_execute_returns_errors_as_data() -> None:
    message = "x" * 550

    async def broken() -> None:
        raise RuntimeError(message)

    async def blocked() -> None:
        await asyncio.Event().wait()

    error = await execute(ToolSpec(broken, Effect.READ), {}, key="broken", timeout_s=1)
    timed_out = await execute(ToolSpec(blocked, Effect.READ), {}, key="blocked", timeout_s=0)

    assert error == {"status": "error", "error": f"RuntimeError: {message}"[:500]}
    assert timed_out["status"] == "error"
    assert timed_out["error"].startswith("TimeoutError:")


@pytest.mark.parametrize("error_type", [ConnectionError, ValueError, TypeError, ToolArgumentError])
async def test_execute_retries_transient_errors_only(
    error_type: type[Exception], backoffs: list[float]
) -> None:
    attempts = 0

    async def flaky(value: str) -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise error_type("failed")
        return value

    result = await execute(
        ToolSpec(flaky, Effect.READ, retries=2), {"value": "report"}, key="flaky", timeout_s=1
    )

    if error_type in (ConnectionError, ValueError):
        assert result == {"status": "ok", "data": "report"}
        assert attempts == 3
        assert len(backoffs) == 2
        assert 0.1 <= backoffs[0] <= 0.2 <= backoffs[1] <= 0.4
    else:
        assert result == {"status": "error", "error": f"{error_type.__name__}: failed"}
        assert attempts == 1
        assert backoffs == []


async def test_idempotency_key_is_stable_across_retries_and_isolated() -> None:
    seen: dict[str, list[str]] = {"first": [], "second": []}
    started = asyncio.Event()

    async def write(value: str) -> str:
        key = idempotency_key()
        seen[value].append(key)
        if len(seen[value]) == 1:
            if all(seen.values()):
                started.set()
            await started.wait()
            assert idempotency_key() == key
            raise ConnectionError("try again")
        return key

    spec = ToolSpec(write, Effect.WRITE, idempotent=True, retries=1)

    async def invoke(value: str, key: str) -> dict[str, object]:
        result = await execute(spec, {"value": value}, key=key, timeout_s=1)
        with pytest.raises(LookupError):
            idempotency_key()
        return result

    first, second = await asyncio.gather(invoke("first", "key-1"), invoke("second", "key-2"))

    assert first == {"status": "ok", "data": "key-1"}
    assert second == {"status": "ok", "data": "key-2"}
    assert seen == {"first": ["key-1", "key-1"], "second": ["key-2", "key-2"]}


async def test_execute_propagates_cancellation(backoffs: list[float]) -> None:
    started = asyncio.Event()

    async def blocked() -> None:
        started.set()
        await asyncio.Event().wait()

    spec = ToolSpec(blocked, Effect.READ, retries=2)
    task = asyncio.create_task(execute(spec, {}, key="cancelled", timeout_s=5))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert backoffs == []
