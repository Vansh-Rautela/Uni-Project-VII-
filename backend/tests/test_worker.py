"""Reminder claiming must be at-most-once (Section 3 default delivery)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from worker.main import CLAIM_DUE

pytestmark = pytest.mark.needs_db


async def _seed(engine: AsyncEngine, remind_at: datetime) -> tuple[uuid.UUID, uuid.UUID]:
    async with async_sessionmaker(engine, expire_on_commit=False)() as s:
        user_id = uuid.uuid4()
        await s.execute(
            sa.text(
                "INSERT INTO users (id, email, password_hash, timezone) "
                "VALUES (:id, :email, 'x', 'UTC')"
            ),
            {"id": user_id, "email": f"{user_id}@example.com"},
        )
        task_id = uuid.uuid4()
        await s.execute(
            sa.text(
                "INSERT INTO tasks (id, user_id, title, status, priority) "
                "VALUES (:id, :user_id, 'Review lease', 'open', 'medium')"
            ),
            {"id": task_id, "user_id": user_id},
        )
        reminder_id = uuid.uuid4()
        await s.execute(
            sa.text(
                "INSERT INTO reminders (id, user_id, task_id, remind_at) "
                "VALUES (:id, :user_id, :task_id, :remind_at)"
            ),
            {"id": reminder_id, "user_id": user_id, "task_id": task_id, "remind_at": remind_at},
        )
        await s.commit()
        return user_id, reminder_id


async def test_due_reminder_is_claimed_once(engine: AsyncEngine) -> None:
    now = datetime.now(UTC)
    _, reminder_id = await _seed(engine, now - timedelta(minutes=5))
    maker = async_sessionmaker(engine, expire_on_commit=False)

    async with maker() as s:
        first = (await s.execute(CLAIM_DUE, {"now": now, "limit": 50})).all()
        await s.commit()
    async with maker() as s:
        second = (await s.execute(CLAIM_DUE, {"now": now, "limit": 50})).all()
        await s.commit()

    assert reminder_id in {row[0] for row in first}
    assert reminder_id not in {row[0] for row in second}, "redelivered after being claimed"


async def test_future_reminder_is_not_claimed(engine: AsyncEngine) -> None:
    now = datetime.now(UTC)
    _, reminder_id = await _seed(engine, now + timedelta(hours=2))
    async with async_sessionmaker(engine, expire_on_commit=False)() as s:
        claimed = (await s.execute(CLAIM_DUE, {"now": now, "limit": 50})).all()
        await s.commit()
    assert reminder_id not in {row[0] for row in claimed}
