"""Adds a request id and the processing time to every response, and makes the id available to the JSON logs."""

import re
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware

from src.observability.logging import request_id_var

# A client may send its own id (tracing across services). Only a short, plain token is kept: anything else (spaces,
# "@", long text) could smuggle personal data or forged log lines into every log line, so a new id is made instead.
_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


def request_id_from(header_value: str | None) -> str:
    if header_value and _VALID_REQUEST_ID.fullmatch(header_value):
        return header_value
    return uuid.uuid4().hex


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        request_id = request_id_from(request.headers.get("X-Request-ID"))
        request.state.request_id = request_id
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
        return response
