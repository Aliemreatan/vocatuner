"""Single-user access token authentication middleware with HttpOnly SSE cookie."""

from __future__ import annotations

import hmac
import secrets
from typing import Awaitable, Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse

COOKIE_NAME = "vocatuner_session"


def generate_access_token() -> str:
    """Generate a URL-safe random single-user session token."""
    return secrets.token_urlsafe(24)


def _matches(candidate: str | None, expected: str) -> bool:
    if not candidate:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


def create_auth_middleware(
    token: str | None,
    enabled: bool,
) -> Callable[[Request, Callable[[Request], Awaitable[Response]]], Awaitable[Response]]:
    """Build FastAPI HTTP middleware enforcing token auth for API and app access."""

    async def auth_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if not enabled or not token:
            return await call_next(request)

        # Allow lightweight health probe without token
        if request.url.path == "/health":
            return await call_next(request)

        query_token = request.query_params.get("token")
        auth_header = request.headers.get("authorization", "")
        bearer_token = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else None
        cookie_token = request.cookies.get(COOKIE_NAME)

        if _matches(query_token, token):
            response = await call_next(request)
            is_https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").lower() == "https"
            response.set_cookie(
                key=COOKIE_NAME,
                value=token,
                httponly=True,
                samesite="lax",
                secure=is_https,
            )
            return response

        if _matches(bearer_token, token) or _matches(cookie_token, token):
            return await call_next(request)

        return JSONResponse(
            status_code=401,
            content={
                "detail": "Unauthorized. Open the studio URL with ?token=<access_token> or send Authorization: Bearer <token>."
            },
        )

    return auth_middleware
