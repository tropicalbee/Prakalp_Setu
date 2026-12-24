from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from dataclasses import dataclass
from typing import Callable, Mapping
from urllib.parse import urlsplit


TOKEN_VERSION = "v1"
RESUME_TOKEN_VERSION = "resume-v1"
DEFAULT_SESSION_TTL_SECONDS = 60 * 60 * 8
MIN_SESSION_TTL_SECONDS = 60
MAX_SESSION_TTL_SECONDS = 60 * 60 * 24 * 30
DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)
_OPAQUE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{32,128}$")


class SessionAuthenticationError(ValueError):
    """Raised when session credentials cannot be authenticated or authorized."""


@dataclass(frozen=True)
class SessionIdentity:
    owner_id: str
    conversation_id: str
    issued_at: int
    expires_at: int


@dataclass(frozen=True)
class IssuedSession:
    identity: SessionIdentity
    token: str


def _base64url_encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _base64url_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    try:
        return base64.b64decode(
            value + padding,
            altchars=b"-_",
            validate=True,
        )
    except (binascii.Error, ValueError) as exc:
        raise SessionAuthenticationError("invalid session token") from exc


def _read_session_ttl(environment: Mapping[str, str]) -> int:
    raw_value = environment.get("SESSION_TTL_SECONDS")
    if raw_value is None:
        return DEFAULT_SESSION_TTL_SECONDS

    try:
        ttl_seconds = int(raw_value)
    except ValueError as exc:
        raise RuntimeError("SESSION_TTL_SECONDS must be an integer") from exc

    if not MIN_SESSION_TTL_SECONDS <= ttl_seconds <= MAX_SESSION_TTL_SECONDS:
        raise RuntimeError(
            "SESSION_TTL_SECONDS must be between "
            f"{MIN_SESSION_TTL_SECONDS} and {MAX_SESSION_TTL_SECONDS}"
        )
    return ttl_seconds


class SessionSigner:
    """Issues and verifies scoped, tamper-evident anonymous session tokens."""

    def __init__(
        self,
        signing_key: bytes,
        *,
        ttl_seconds: int = DEFAULT_SESSION_TTL_SECONDS,
        clock: Callable[[], float] = time.time,
        persistent_key: bool = True,
    ) -> None:
        if len(signing_key) < 32:
            raise ValueError("session signing key must contain at least 32 bytes")
        if not MIN_SESSION_TTL_SECONDS <= ttl_seconds <= MAX_SESSION_TTL_SECONDS:
            raise ValueError("session TTL is outside the supported range")

        self._signing_key = signing_key
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self.persistent_key = persistent_key

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str] | None = None,
        *,
        development_key_factory: Callable[[], bytes] | None = None,
    ) -> SessionSigner:
        values = os.environ if environment is None else environment
        configured_key = values.get("SESSION_SIGNING_KEY")
        app_environment = values.get("APP_ENV", "development").strip().lower()

        if configured_key:
            signing_key = configured_key.encode("utf-8")
            persistent_key = True
        else:
            if app_environment in {"production", "prod"}:
                raise RuntimeError(
                    "SESSION_SIGNING_KEY is required when APP_ENV is production"
                )
            signing_key = development_key_factory() if development_key_factory else secrets.token_bytes(32)
            persistent_key = development_key_factory is not None

        return cls(
            signing_key,
            ttl_seconds=_read_session_ttl(values),
            persistent_key=persistent_key,
        )

    def issue(self) -> IssuedSession:
        return self._issue(
            owner_id=secrets.token_urlsafe(32),
            conversation_id=secrets.token_urlsafe(32),
            expires_at=int(self._clock()) + self._ttl_seconds,
        )

    def renew(self, identity: SessionIdentity, *, not_after: float) -> IssuedSession:
        return self._issue(
            owner_id=identity.owner_id,
            conversation_id=identity.conversation_id,
            expires_at=min(int(self._clock()) + self._ttl_seconds, int(not_after)),
        )

    def issue_resume(self, identity: SessionIdentity, *, expires_at: float) -> IssuedSession:
        return self._issue(
            owner_id=identity.owner_id,
            conversation_id=identity.conversation_id,
            expires_at=int(expires_at),
            token_version=RESUME_TOKEN_VERSION,
        )

    def _issue(
        self, *, owner_id: str, conversation_id: str, expires_at: int,
        token_version: str = TOKEN_VERSION,
    ) -> IssuedSession:
        now = int(self._clock())
        if expires_at <= now:
            raise SessionAuthenticationError("session has expired")
        identity = SessionIdentity(
            owner_id=owner_id,
            conversation_id=conversation_id,
            issued_at=now,
            expires_at=expires_at,
        )
        payload = {
            "conversation_id": identity.conversation_id,
            "expires_at": identity.expires_at,
            "issued_at": identity.issued_at,
            "owner_id": identity.owner_id,
        }
        encoded_payload = _base64url_encode(
            json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        )
        signed_value = f"{token_version}.{encoded_payload}".encode("ascii")
        signature = hmac.new(
            self._signing_key,
            signed_value,
            hashlib.sha256,
        ).digest()
        token = f"{token_version}.{encoded_payload}.{_base64url_encode(signature)}"
        return IssuedSession(identity=identity, token=token)

    def verify(self, token: str) -> SessionIdentity:
        return self._verify(token, token_version=TOKEN_VERSION)

    def verify_resume(self, token: str) -> SessionIdentity:
        return self._verify(token, token_version=RESUME_TOKEN_VERSION)

    def _verify(self, token: str, *, token_version: str) -> SessionIdentity:
        if not isinstance(token, str) or not token.isascii() or len(token) > 2048:
            raise SessionAuthenticationError("invalid session token")
        try:
            version, encoded_payload, encoded_signature = token.split(".")
        except ValueError as exc:
            raise SessionAuthenticationError("invalid session token") from exc

        if version != token_version:
            raise SessionAuthenticationError("invalid session token")

        signed_value = f"{version}.{encoded_payload}".encode("ascii")
        supplied_signature = _base64url_decode(encoded_signature)
        expected_signature = hmac.new(
            self._signing_key,
            signed_value,
            hashlib.sha256,
        ).digest()
        if not hmac.compare_digest(supplied_signature, expected_signature):
            raise SessionAuthenticationError("invalid session token")

        try:
            payload = json.loads(_base64url_decode(encoded_payload))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise SessionAuthenticationError("invalid session token") from exc

        if not isinstance(payload, dict) or set(payload) != {
            "conversation_id",
            "expires_at",
            "issued_at",
            "owner_id",
        }:
            raise SessionAuthenticationError("invalid session token")

        owner_id = payload["owner_id"]
        conversation_id = payload["conversation_id"]
        issued_at = payload["issued_at"]
        expires_at = payload["expires_at"]
        if (
            not isinstance(owner_id, str)
            or not _OPAQUE_ID_PATTERN.fullmatch(owner_id)
            or not isinstance(conversation_id, str)
            or not _OPAQUE_ID_PATTERN.fullmatch(conversation_id)
            or type(issued_at) is not int
            or type(expires_at) is not int
        ):
            raise SessionAuthenticationError("invalid session token")

        now = int(self._clock())
        if issued_at > now + 60 or expires_at <= issued_at or expires_at <= now:
            raise SessionAuthenticationError("session token has expired")

        return SessionIdentity(
            owner_id=owner_id,
            conversation_id=conversation_id,
            issued_at=issued_at,
            expires_at=expires_at,
        )

    def authenticate_header(self, authorization: str | None) -> SessionIdentity:
        if not authorization:
            raise SessionAuthenticationError("missing session credentials")

        scheme, separator, token = authorization.partition(" ")
        if separator != " " or scheme.lower() != "bearer" or not token:
            raise SessionAuthenticationError("invalid session credentials")
        if " " in token:
            raise SessionAuthenticationError("invalid session credentials")
        return self.verify(token)

    @staticmethod
    def authorize_conversation(
        identity: SessionIdentity,
        conversation_id: str,
    ) -> None:
        if not _OPAQUE_ID_PATTERN.fullmatch(conversation_id) or not hmac.compare_digest(identity.conversation_id, conversation_id):
            raise SessionAuthenticationError("conversation access denied")


def resume_cookie_samesite(environment: Mapping[str, str] | None = None) -> str:
    values = os.environ if environment is None else environment
    samesite = values.get("RESUME_COOKIE_SAMESITE", "lax").strip().lower()
    if samesite not in {"lax", "strict", "none"}:
        raise RuntimeError("RESUME_COOKIE_SAMESITE must be lax, strict or none")
    return samesite


def resume_origin_allowed(
    origin: str | None, allowed: tuple[str, ...], samesite: str,
) -> bool:
    # A cross-site cookie is sent from any page, so the Origin must then be present.
    if not origin:
        return samesite != "none"
    return origin in allowed


class SecurityHeadersMiddleware:
    """Pure ASGI, so streamed replies are passed through without buffering."""

    def __init__(self, app, *, production: bool = False) -> None:
        self.app = app
        self._headers = [
            (b"x-content-type-options", b"nosniff"),
            (b"x-frame-options", b"DENY"),
            (b"referrer-policy", b"no-referrer"),
        ]
        if production:
            self._headers.append((b"strict-transport-security", b"max-age=31536000"))

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        headers = list(self._headers)
        # The development docs pages load scripts, which this policy would block.
        if not (path in {"/docs", "/redoc", "/openapi.json"} or path.startswith("/docs/")):
            headers.append(
                (b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'")
            )

        async def send_with_headers(message) -> None:
            if message["type"] == "http.response.start":
                message = {**message, "headers": [*message.get("headers", []), *headers]}
            await send(message)

        await self.app(scope, receive, send_with_headers)


def configured_cors_origins(
    environment: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    values = os.environ if environment is None else environment
    raw_origins = values.get("CORS_ALLOWED_ORIGINS")
    origins = (
        tuple(part.strip() for part in raw_origins.split(",") if part.strip())
        if raw_origins is not None
        else DEFAULT_CORS_ORIGINS
    )
    if not origins:
        raise RuntimeError("CORS_ALLOWED_ORIGINS must contain at least one origin")

    normalized: list[str] = []
    for origin in origins:
        parsed = urlsplit(origin)
        if (
            origin == "*"
            or parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
        ):
            raise RuntimeError(f"invalid allowed CORS origin: {origin!r}")
        canonical_origin = f"{parsed.scheme}://{parsed.netloc}"
        if canonical_origin not in normalized:
            normalized.append(canonical_origin)
    return tuple(normalized)
