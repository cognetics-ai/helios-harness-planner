"""Execute domain tools with bounded retries and task-local idempotency keys."""

import asyncio
import json
from contextvars import ContextVar
from hashlib import sha256
from random import uniform
from typing import Any

from helios.errors import ToolArgumentError
from helios.redaction import redact
from helios.tools.registry import ToolSpec

_idempotency_key: ContextVar[str] = ContextVar("helios_idempotency_key")


def idempotency_key() -> str:
    return _idempotency_key.get()


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return sha256(encoded).hexdigest()


def args_sha256(args: dict[str, Any]) -> str:
    return _canonical_sha256(args)


def action_id(run_id: str, milestone_id: str, tool: str, args: dict[str, Any]) -> str:
    return _canonical_sha256((run_id, milestone_id, tool, args))[:32]


async def execute(
    spec: ToolSpec, args: dict[str, Any], *, key: str, timeout_s: float
) -> dict[str, Any]:
    token = _idempotency_key.set(key)
    retries_left = spec.retries
    delay = 0.2
    try:
        while True:
            try:
                async with asyncio.timeout(timeout_s):
                    data = await spec.fn(**args)
            except (TypeError, ToolArgumentError):
                raise
            except Exception:
                if retries_left <= 0:
                    raise
            else:
                return {"status": "ok", "data": data}

            retries_left -= 1
            # Jitter keeps parallel workers from retrying in step.
            await asyncio.sleep(uniform(delay / 2, delay))  # noqa: S311
            delay = min(delay * 2, 5)
    except Exception as exc:
        return {"status": "error", "error": redact(f"{type(exc).__name__}: {exc}")[:500]}
    finally:
        _idempotency_key.reset(token)
