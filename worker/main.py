"""Reminder delivery worker.

Lifecycle role: the out-of-band half of ``set_reminder``. Reminders are rows;
this process turns due rows into in-app notifications (Section 3's default:
no email, no SMS).

Why this is a *separate process* rather than a thread inside the API: with
more than one API worker, an in-process scheduler fires every reminder once
per worker. Claiming rows with ``FOR UPDATE SKIP LOCKED`` makes delivery
at-most-once even if this process is accidentally started twice.
"""

from __future__ import annotations

import asyncio
import contextlib
import signal
from datetime import UTC, datetime

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from sqlalchemy import text

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.db.session import dispose_engine, get_sessionmaker

log = get_logger(__name__)

POLL_SECONDS = 30

# One statement: claim at most `limit` due rows and mark them delivered.
# SKIP LOCKED means a second worker takes different rows instead of blocking.
CLAIM_DUE = text(
    """
    WITH due AS (
        SELECT id FROM reminders
        WHERE delivered_at IS NULL AND remind_at <= :now
        ORDER BY remind_at
        FOR UPDATE SKIP LOCKED
        LIMIT :limit
    )
    UPDATE reminders r SET delivered_at = :now
    FROM due
    WHERE r.id = due.id
    RETURNING r.id, r.user_id, r.task_id, r.remind_at
    """
)


async def deliver_due_reminders(limit: int = 50) -> int:
    """Claim and deliver due reminders. Returns how many were delivered."""
    async with get_sessionmaker()() as session:
        now = datetime.now(UTC)
        rows = (await session.execute(CLAIM_DUE, {"now": now, "limit": limit})).all()
        await session.commit()

    for reminder_id, user_id, task_id, remind_at in rows:
        # Phase 9 surfaces these in the UI. Until then, delivery is the log
        # line plus the delivered_at stamp -- stated plainly rather than
        # described as a notification system.
        log.info(
            "reminder_delivered",
            reminder_id=str(reminder_id),
            user_id=str(user_id),
            task_id=str(task_id),
            remind_at=remind_at.isoformat(),
        )
    return len(rows)


async def run() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)

    scheduler = AsyncIOScheduler()
    scheduler.add_job(
        deliver_due_reminders,
        "interval",
        seconds=POLL_SECONDS,
        id="deliver_due_reminders",
        max_instances=1,
        coalesce=True,
    )
    scheduler.start()
    log.info("worker_started", poll_seconds=POLL_SECONDS)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop.set)
    await stop.wait()

    scheduler.shutdown(wait=False)
    await dispose_engine()
    log.info("worker_stopped")


if __name__ == "__main__":
    asyncio.run(run())
