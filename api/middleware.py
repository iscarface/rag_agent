"""Middleware: request ID, structured logging, optional API key auth."""

import logging
import time
import uuid

from fastapi import Request, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware

from config import get_settings

logger = logging.getLogger(__name__)


def get_request_id(request: Request) -> str:
    """Get or create request ID from state or X-Request-ID header."""
    if not hasattr(request.state, "request_id"):
        request.state.request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    return request.state.request_id


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Assign request_id and log request/response with latency."""

    async def dispatch(self, request: Request, call_next):
        request_id = get_request_id(request)
        start = time.perf_counter()
        logger.info(
            "request_start",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
            },
        )
        response = await call_next(request)
        latency_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "request_end",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": round(latency_ms, 2),
            },
        )
        response.headers["X-Request-ID"] = request_id
        return response


async def api_key_auth_dependency(request: Request) -> None:
    """Raise 401 if API_KEY is configured and request does not provide it."""
    settings = get_settings()
    if not settings.api_key:
        return
    auth = request.headers.get("Authorization")
    if auth and auth.startswith("Bearer "):
        token = auth[7:]
        if token == settings.api_key:
            return
    raise HTTPException(status_code=401, detail="Invalid or missing API key")
