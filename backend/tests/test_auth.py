"""Authentication and the per-user isolation it enables (Section 15)."""

from __future__ import annotations

import uuid

import pytest
from httpx import AsyncClient

from app.core.config import Settings
from app.core.security import (
    InvalidToken,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)

pytestmark = pytest.mark.needs_db


def _settings(**kwargs: object) -> Settings:
    return Settings(_env_file=None, **kwargs)  # type: ignore[arg-type,call-arg]


# --- primitives (no database) --------------------------------------------


@pytest.mark.parametrize("password", ["correct-horse", "ünïcôde-påss", "x" * 128])
def test_password_round_trip(password: str) -> None:
    hashed = hash_password(password)
    assert hashed != password
    assert verify_password(password, hashed)
    assert not verify_password(password + "!", hashed)


def test_verify_tolerates_a_garbage_hash() -> None:
    """The login path compares against a placeholder when the user is unknown."""
    assert not verify_password("anything", "not-a-hash")


def test_token_round_trip() -> None:
    settings = _settings(jwt_secret="t" * 40)
    user_id = uuid.uuid4()
    assert decode_access_token(create_access_token(user_id, settings), settings) == user_id


def test_token_signed_with_another_key_is_rejected() -> None:
    token = create_access_token(uuid.uuid4(), _settings(jwt_secret="a" * 40))
    with pytest.raises(InvalidToken):
        decode_access_token(token, _settings(jwt_secret="b" * 40))


def test_unsigned_token_is_rejected() -> None:
    """The algorithm is pinned; accepting the token's own header is how
    `alg: none` works."""
    import jwt

    settings = _settings(jwt_secret="t" * 40)
    forged = jwt.encode({"sub": str(uuid.uuid4()), "exp": 9999999999}, "", algorithm="none")
    with pytest.raises(InvalidToken):
        decode_access_token(forged, settings)


def test_expired_token_is_rejected() -> None:
    settings = _settings(jwt_secret="t" * 40, jwt_access_ttl_minutes=-1)
    token = create_access_token(uuid.uuid4(), settings)
    with pytest.raises(InvalidToken):
        decode_access_token(token, settings)


# --- endpoints ------------------------------------------------------------


async def test_register_then_login(app_client: AsyncClient) -> None:
    body = {"email": f"{uuid.uuid4().hex[:8]}@example.com", "password": "correct-horse-battery"}
    registered = await app_client.post("/auth/register", json=body)
    assert registered.status_code == 201
    assert registered.json()["email"] == body["email"]

    logged_in = await app_client.post("/auth/login", json=body)
    assert logged_in.status_code == 200
    assert logged_in.json()["user_id"] == registered.json()["user_id"]


async def test_duplicate_email_is_rejected(app_client: AsyncClient) -> None:
    body = {"email": f"{uuid.uuid4().hex[:8]}@example.com", "password": "correct-horse-battery"}
    assert (await app_client.post("/auth/register", json=body)).status_code == 201
    second = await app_client.post("/auth/register", json=body)
    assert second.status_code == 409


async def test_wrong_password_is_rejected(app_client: AsyncClient) -> None:
    body = {"email": f"{uuid.uuid4().hex[:8]}@example.com", "password": "correct-horse-battery"}
    await app_client.post("/auth/register", json=body)
    bad = await app_client.post("/auth/login", json={**body, "password": "wrong"})
    assert bad.status_code == 401


async def test_unknown_email_is_rejected(app_client: AsyncClient) -> None:
    response = await app_client.post(
        "/auth/login", json={"email": "nobody@example.com", "password": "whatever"}
    )
    assert response.status_code == 401


async def test_short_password_is_rejected(app_client: AsyncClient) -> None:
    response = await app_client.post(
        "/auth/register", json={"email": "a@example.com", "password": "short"}
    )
    assert response.status_code == 422


@pytest.mark.parametrize("path", ["/sessions", "/tasks", "/documents", "/memories"])
async def test_protected_routes_need_a_token(app_client: AsyncClient, path: str) -> None:
    assert (await app_client.get(path)).status_code == 401


async def test_garbage_token_is_rejected(app_client: AsyncClient) -> None:
    response = await app_client.get("/tasks", headers={"Authorization": "Bearer not.a.token"})
    assert response.status_code == 401
