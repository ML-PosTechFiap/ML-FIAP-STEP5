"""Structured JSON logs with the request id. One JSON object per line, on stderr.

The formatter prints the message, a fixed set of fields and the `fields` dict that a call passes in `extra`. It never
prints the arguments of an exception: only its type, because an exception message can carry the user's text.
"""

import json
import logging
import os
from contextvars import ContextVar
from datetime import UTC, datetime

# Set by the request middleware; "-" outside a request (startup, jobs).
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

NAMESPACE = "support_copilot"
_HANDLER_NAME = "support_copilot_json"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_var.get(),
            "message": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update({key: value for key, value in fields.items() if key not in payload})
        if record.exc_info and record.exc_info[0] is not None:
            payload["exc_type"] = record.exc_info[0].__name__
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str | None = None) -> None:
    """Adds the JSON handler to the `support_copilot` loggers once. LOG_LEVEL (default INFO) sets the level."""
    logger = logging.getLogger(NAMESPACE)
    wanted = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    logger.setLevel(wanted if wanted in logging.getLevelNamesMapping() else "INFO")
    if any(handler.get_name() == _HANDLER_NAME for handler in logger.handlers):
        return
    handler = logging.StreamHandler()
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
