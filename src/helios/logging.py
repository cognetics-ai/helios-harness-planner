"""JSON log lines for run progress. They carry identifiers and status, never goals or data."""

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any, TextIO

from helios.redaction import redact

logger = logging.getLogger("helios")
_FIELD = "helios_fields"


def log_event(name: str, **fields: Any) -> None:
    """Log one harness event. Fields that are None are left out."""
    if logger.isEnabledFor(logging.INFO):
        logger.info(name, extra={_FIELD: {k: v for k, v in fields.items() if v is not None}})


def _clean(value: Any) -> Any:
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(item) for item in value]
    return value


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": redact(record.getMessage()),
            **_clean(getattr(record, _FIELD, {})),
        }
        if record.exc_info:
            entry["exception"] = redact(self.formatException(record.exc_info))
        return json.dumps(entry, ensure_ascii=False, default=str)


def configure_logging(*, level: int = logging.INFO, stream: TextIO | None = None) -> None:
    """Send ``helios`` logs to one stream as JSON. Calling it again replaces the handler."""
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(JsonFormatter())
    logger.handlers[:] = [handler]
    logger.setLevel(level)
    logger.propagate = False
