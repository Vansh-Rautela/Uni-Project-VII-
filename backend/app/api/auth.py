"""Registration, login, and the dependency that resolves the current user.

Lifecycle role: the origin of ``user_id``. Every repository call and every
tool execution is scoped by the value this module extracts from a verified
token -- never by anything a model produced (Section 8).
"""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.api.deps import DbDep, SettingsDep
from app.api.schemas import LoginRequest, RegisterRequest, TokenResponse
from app.core.security import (
    DUMMY_HASH,
    InvalidToken,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from app.db.models import User
from app.db.repositories import UserRepository

router = APIRouter(prefix="/auth", tags=["auth"])
bearer = HTTPBearer(auto_error=False)

CREDENTIALS_ERROR = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Email or password is incorrect.",
    headers={"WWW-Authenticate": "Bearer"},
)


@router.post("/register", response_model=TokenResponse, status_code=201)
async def register(body: RegisterRequest, db: DbDep, settings: SettingsDep) -> TokenResponse:
    users = UserRepository(db)
    if await users.by_email(body.email):
        raise HTTPException(status_code=409, detail="That email is already registered.")
    user = await users.create(body.email, hash_password(body.password), body.timezone)
    user.display_name = body.display_name
    await db.commit()
    return TokenResponse(
        access_token=create_access_token(user.id, settings),
        user_id=user.id,
        email=user.email,
    )


@router.post("/login", response_model=TokenResponse)
async def login(body: LoginRequest, db: DbDep, settings: SettingsDep) -> TokenResponse:
    user = await UserRepository(db).by_email(body.email)
    # Verify even when the account does not exist, so a wrong email and a
    # wrong password take comparable time and neither reveals which it was.
    matched = verify_password(body.password, user.password_hash if user else DUMMY_HASH)
    if user is None or not matched:
        raise CREDENTIALS_ERROR
    return TokenResponse(
        access_token=create_access_token(user.id, settings),
        user_id=user.id,
        email=user.email,
    )


async def current_user(
    db: DbDep,
    settings: SettingsDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)] = None,
) -> User:
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sign in to continue.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        user_id: uuid.UUID = decode_access_token(credentials.credentials, settings)
    except InvalidToken as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Your session is not valid: {exc}",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    user = await UserRepository(db).by_id(user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unknown account.")
    return user


CurrentUser = Annotated[User, Depends(current_user)]
