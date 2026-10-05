"""Password hashing and JWT issuing/verification.

Lifecycle role: establishes *who* a request belongs to. The ``user_id`` that
every repository and every tool call is scoped by originates here and nowhere
else -- never from model output (Section 8).
"""

from __future__ import annotations

import secrets
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import Argon2Error

from app.core.config import Settings

_hasher = PasswordHasher()

#: A real hash of a random secret. Login verifies against this when the email
#: is unknown, so a wrong email and a wrong password cost about the same time
#: and the response does not reveal which accounts exist.
DUMMY_HASH = _hasher.hash(secrets.token_urlsafe(32))


class InvalidToken(Exception):
    """Token is missing, malformed, expired or signed with the wrong key."""


def hash_password(plain: str) -> str:
    return _hasher.hash(plain)


def verify_password(plain: str, hashed: str) -> bool:
    """Never raises. A malformed stored hash is a failed verification, not a
    500 -- the login path deliberately verifies against a dummy hash when the
    account does not exist."""
    try:
        return _hasher.verify(hashed, plain)
    except (Argon2Error, ValueError, TypeError):
        return False


def create_access_token(user_id: uuid.UUID, settings: Settings) -> str:
    now = datetime.now(UTC)
    payload: dict[str, Any] = {
        "sub": str(user_id),
        "iat": now,
        "exp": now + timedelta(minutes=settings.jwt_access_ttl_minutes),
        "jti": uuid.uuid4().hex,
    }
    return jwt.encode(
        payload, settings.jwt_secret.get_secret_value(), algorithm=settings.jwt_algorithm
    )


def decode_access_token(token: str, settings: Settings) -> uuid.UUID:
    """Return the subject, or raise :class:`InvalidToken`.

    The algorithm is pinned to the configured one: accepting the token's own
    ``alg`` header is how ``alg: none`` and HS/RS confusion attacks work.
    """
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
            options={"require": ["exp", "sub"]},
        )
    except jwt.PyJWTError as exc:
        raise InvalidToken(str(exc)) from exc
    try:
        return uuid.UUID(payload["sub"])
    except (KeyError, ValueError) as exc:
        raise InvalidToken("subject is not a user id") from exc
