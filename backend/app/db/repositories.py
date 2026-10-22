"""Data access, scoped by user.

Lifecycle role: **the isolation boundary.** Every method here takes a
``user_id`` as its first argument and puts it in the WHERE clause. Nothing
above this layer writes raw SQL, so "is this query user-scoped?" is a question
with one place to look (Section 15).

The repositories are deliberately thin: they hold queries, not decisions.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    Chunk,
    Document,
    LongTermMemory,
    Message,
    Reminder,
    Session,
    Task,
    ToolAuditLog,
    Trace,
    User,
)


def _rowcount(result: Any) -> int:
    """``rowcount`` lives on ``CursorResult``, which DML returns but the
    declared ``Result`` type does not expose."""
    return int(getattr(result, "rowcount", 0) or 0)


class UserRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create(self, email: str, password_hash: str, timezone: str = "Asia/Kolkata") -> User:
        user = User(email=email.lower().strip(), password_hash=password_hash, timezone=timezone)
        self.db.add(user)
        await self.db.flush()
        return user

    async def by_email(self, email: str) -> User | None:
        result = await self.db.execute(sa.select(User).where(User.email == email.lower().strip()))
        return result.scalar_one_or_none()

    async def by_id(self, user_id: uuid.UUID) -> User | None:
        return await self.db.get(User, user_id)


class SessionRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create(
        self, user_id: uuid.UUID, title: str | None = None, timezone: str = "Asia/Kolkata"
    ) -> Session:
        session = Session(user_id=user_id, title=title, timezone=timezone)
        self.db.add(session)
        await self.db.flush()
        return session

    async def get(self, user_id: uuid.UUID, session_id: uuid.UUID) -> Session | None:
        result = await self.db.execute(
            sa.select(Session).where(Session.id == session_id, Session.user_id == user_id)
        )
        return result.scalar_one_or_none()

    async def list_all(self, user_id: uuid.UUID) -> list[Session]:
        result = await self.db.execute(
            sa.select(Session)
            .where(Session.user_id == user_id)
            .order_by(Session.last_active_at.desc())
        )
        return list(result.scalars().all())

    async def touch(self, user_id: uuid.UUID, session_id: uuid.UUID) -> None:
        await self.db.execute(
            sa.update(Session)
            .where(Session.id == session_id, Session.user_id == user_id)
            .values(last_active_at=datetime.now(UTC))
        )


class MessageRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def append(
        self,
        user_id: uuid.UUID,
        session_id: uuid.UUID,
        role: str,
        content: str,
        request_id: str | None = None,
    ) -> Message:
        next_index = (
            await self.db.execute(
                sa.select(sa.func.coalesce(sa.func.max(Message.turn_index), -1) + 1).where(
                    Message.session_id == session_id, Message.user_id == user_id
                )
            )
        ).scalar_one()
        message = Message(
            user_id=user_id,
            session_id=session_id,
            role=role,
            content=content,
            turn_index=next_index,
            request_id=request_id,
        )
        self.db.add(message)
        await self.db.flush()
        return message

    async def recent(
        self, user_id: uuid.UUID, session_id: uuid.UUID, limit: int = 8
    ) -> list[Message]:
        """Most recent turns, returned oldest-first for prompt assembly."""
        result = await self.db.execute(
            sa.select(Message)
            .where(Message.session_id == session_id, Message.user_id == user_id)
            .order_by(Message.turn_index.desc())
            .limit(limit)
        )
        return list(reversed(result.scalars().all()))


class DocumentRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create(self, user_id: uuid.UUID, **fields: Any) -> Document:
        document = Document(user_id=user_id, **fields)
        self.db.add(document)
        await self.db.flush()
        return document

    async def get(self, user_id: uuid.UUID, document_id: uuid.UUID) -> Document | None:
        result = await self.db.execute(
            sa.select(Document).where(Document.id == document_id, Document.user_id == user_id)
        )
        return result.scalar_one_or_none()

    async def by_sha(self, user_id: uuid.UUID, sha256: str) -> Document | None:
        result = await self.db.execute(
            sa.select(Document).where(Document.user_id == user_id, Document.sha256 == sha256)
        )
        return result.scalar_one_or_none()

    async def list_all(self, user_id: uuid.UUID) -> list[Document]:
        result = await self.db.execute(
            sa.select(Document)
            .where(Document.user_id == user_id)
            .order_by(Document.created_at.desc())
        )
        return list(result.scalars().all())

    async def delete(self, user_id: uuid.UUID, document_id: uuid.UUID) -> bool:
        result = await self.db.execute(
            sa.delete(Document).where(Document.id == document_id, Document.user_id == user_id)
        )
        return _rowcount(result) > 0

    async def set_status(
        self, user_id: uuid.UUID, document_id: uuid.UUID, status: str, error: str | None = None
    ) -> None:
        await self.db.execute(
            sa.update(Document)
            .where(Document.id == document_id, Document.user_id == user_id)
            .values(status=status, error=error)
        )


class ChunkRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def bulk_add(self, chunks: list[Chunk]) -> None:
        self.db.add_all(chunks)
        await self.db.flush()

    async def get_many(self, user_id: uuid.UUID, ids: list[uuid.UUID]) -> list[Chunk]:
        if not ids:
            return []
        result = await self.db.execute(
            sa.select(Chunk).where(Chunk.user_id == user_id, Chunk.id.in_(ids))
        )
        return list(result.scalars().all())

    async def lexical_search(
        self,
        user_id: uuid.UUID,
        query: str,
        k: int,
        document_ids: list[uuid.UUID] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Full-text search, ranked by ts_rank_cd.

        The lexical leg of hybrid retrieval. It exists because embeddings are
        weakest where documents are most specific -- clause numbers, party
        names, amounts. ``websearch_to_tsquery`` is used rather than
        ``plainto_tsquery`` because it tolerates punctuation and quoted
        phrases instead of erroring on them.
        """
        tsvector = sa.func.to_tsvector("english", Chunk.text)
        tsquery = sa.func.websearch_to_tsquery("english", query)
        rank = sa.func.ts_rank_cd(tsvector, tsquery).label("rank")
        statement = (
            sa.select(Chunk, rank)
            .where(Chunk.user_id == user_id, tsvector.op("@@")(tsquery))
            .order_by(rank.desc())
            .limit(k)
        )
        if document_ids:
            statement = statement.where(Chunk.document_id.in_(document_ids))
        result = await self.db.execute(statement)
        return [(chunk, float(score)) for chunk, score in result.all()]

    async def search(
        self,
        user_id: uuid.UUID,
        embedding: list[float],
        k: int,
        document_ids: list[uuid.UUID] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Nearest chunks by cosine distance, with their similarity scores.

        Vectors are normalised, so ``similarity = 1 - cosine_distance``.
        """
        distance = Chunk.embedding.cosine_distance(embedding).label("distance")
        query = (
            sa.select(Chunk, distance)
            .where(Chunk.user_id == user_id, Chunk.embedding.is_not(None))
            .order_by(distance)
            .limit(k)
        )
        if document_ids:
            query = query.where(Chunk.document_id.in_(document_ids))
        result = await self.db.execute(query)
        return [(chunk, 1.0 - float(dist)) for chunk, dist in result.all()]


class TaskRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create(self, user_id: uuid.UUID, **fields: Any) -> Task:
        task = Task(user_id=user_id, **fields)
        self.db.add(task)
        await self.db.flush()
        return task

    async def get(self, user_id: uuid.UUID, task_id: uuid.UUID) -> Task | None:
        result = await self.db.execute(
            sa.select(Task).where(Task.id == task_id, Task.user_id == user_id)
        )
        return result.scalar_one_or_none()

    async def list_all(
        self,
        user_id: uuid.UUID,
        status: str | None = None,
        due_before: datetime | None = None,
        limit: int = 50,
    ) -> list[Task]:
        query = sa.select(Task).where(Task.user_id == user_id)
        if status:
            query = query.where(Task.status == status)
        if due_before:
            query = query.where(Task.due_at.is_not(None), Task.due_at <= due_before)
        result = await self.db.execute(
            query.order_by(Task.due_at.nulls_last(), Task.created_at.desc()).limit(limit)
        )
        return list(result.scalars().all())

    async def update(self, user_id: uuid.UUID, task_id: uuid.UUID, **fields: Any) -> Task | None:
        """Apply only the fields the caller actually set.

        ``update_task`` leaves unmentioned fields alone, so a model that
        changes the status cannot blank the notes by omission.
        """
        task = await self.get(user_id, task_id)
        if task is None:
            return None
        for name, value in fields.items():
            if value is not None:
                setattr(task, name, value)
        await self.db.flush()
        return task

    async def stats(self, user_id: uuid.UUID, metric: str, now: datetime) -> dict[str, int]:
        """Fixed aggregates, computed in SQL. Section 8: no model does arithmetic."""
        mine = Task.user_id == user_id
        if metric == "count_by_status":
            column = Task.status
        elif metric == "count_by_priority":
            column = Task.priority
        elif metric == "overdue_count":
            result = await self.db.execute(
                sa.select(sa.func.count())
                .select_from(Task)
                .where(
                    mine,
                    Task.due_at.is_not(None),
                    Task.due_at < now,
                    Task.status.in_(("open", "in_progress")),
                )
            )
            return {"overdue": int(result.scalar_one())}
        elif metric == "due_this_week":
            result = await self.db.execute(
                sa.select(sa.func.count())
                .select_from(Task)
                .where(
                    mine,
                    Task.due_at.is_not(None),
                    Task.due_at >= now,
                    Task.due_at < now + timedelta(days=7),
                    Task.status.in_(("open", "in_progress")),
                )
            )
            return {"due_this_week": int(result.scalar_one())}
        else:  # pragma: no cover - the schema's Literal already blocks this
            raise ValueError(f"unknown metric {metric!r}")

        rows = await self.db.execute(
            sa.select(column, sa.func.count()).where(mine).group_by(column)
        )
        return {str(key): int(count) for key, count in rows.all()}


class ReminderRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create(self, user_id: uuid.UUID, task_id: uuid.UUID, remind_at: datetime) -> Reminder:
        reminder = Reminder(user_id=user_id, task_id=task_id, remind_at=remind_at)
        self.db.add(reminder)
        await self.db.flush()
        return reminder

    async def for_task(self, user_id: uuid.UUID, task_id: uuid.UUID) -> list[Reminder]:
        result = await self.db.execute(
            sa.select(Reminder)
            .where(Reminder.user_id == user_id, Reminder.task_id == task_id)
            .order_by(Reminder.remind_at)
        )
        return list(result.scalars().all())


class AuditRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def record(self, entry: ToolAuditLog) -> ToolAuditLog:
        self.db.add(entry)
        await self.db.flush()
        return entry

    async def by_idempotency_key(self, user_id: uuid.UUID, key: str) -> ToolAuditLog | None:
        result = await self.db.execute(
            sa.select(ToolAuditLog).where(
                ToolAuditLog.user_id == user_id,
                ToolAuditLog.idempotency_key == key,
                ToolAuditLog.validation_ok.is_(True),
            )
        )
        return result.scalars().first()

    async def for_request(self, user_id: uuid.UUID, request_id: str) -> list[ToolAuditLog]:
        result = await self.db.execute(
            sa.select(ToolAuditLog)
            .where(ToolAuditLog.user_id == user_id, ToolAuditLog.request_id == request_id)
            .order_by(ToolAuditLog.proposed_at)
        )
        return list(result.scalars().all())


class TraceRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def save(self, trace: Trace) -> Trace:
        self.db.add(trace)
        await self.db.flush()
        return trace

    async def get(self, user_id: uuid.UUID, request_id: str) -> Trace | None:
        result = await self.db.execute(
            sa.select(Trace).where(Trace.request_id == request_id, Trace.user_id == user_id)
        )
        return result.scalar_one_or_none()


class MemoryRepository:
    """Long-term memory. Retrieval and listing only until Phase 5."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def list_all(self, user_id: uuid.UUID) -> list[LongTermMemory]:
        result = await self.db.execute(
            sa.select(LongTermMemory)
            .where(LongTermMemory.user_id == user_id)
            .order_by(LongTermMemory.created_at.desc())
        )
        return list(result.scalars().all())

    async def search(
        self, user_id: uuid.UUID, embedding: list[float], k: int, min_similarity: float
    ) -> list[tuple[LongTermMemory, float]]:
        distance = LongTermMemory.embedding.cosine_distance(embedding).label("distance")
        result = await self.db.execute(
            sa.select(LongTermMemory, distance)
            .where(LongTermMemory.user_id == user_id, LongTermMemory.embedding.is_not(None))
            .order_by(distance)
            .limit(k)
        )
        return [
            (memory, 1.0 - float(dist))
            for memory, dist in result.all()
            if 1.0 - float(dist) >= min_similarity
        ]

    async def delete(self, user_id: uuid.UUID, memory_id: uuid.UUID) -> bool:
        result = await self.db.execute(
            sa.delete(LongTermMemory).where(
                LongTermMemory.id == memory_id, LongTermMemory.user_id == user_id
            )
        )
        return _rowcount(result) > 0

    async def delete_all(self, user_id: uuid.UUID) -> int:
        result = await self.db.execute(
            sa.delete(LongTermMemory).where(LongTermMemory.user_id == user_id)
        )
        return _rowcount(result)
