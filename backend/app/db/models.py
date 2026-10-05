"""SQLAlchemy 2.x models for Section 10's data model.

Lifecycle role: the single datastore (D5). PostgreSQL holds relational data,
embeddings (pgvector) and the audit/trace record.

Two invariants hold across every table here:

* **Per-user isolation.** Every user-owned row carries ``user_id`` and is
  filtered by it in every query (Section 15). ``user_id`` always comes from
  the verified auth token, never from model output (Section 8).
* **Auditability.** A response must be reconstructible from its trace, so
  ``traces`` and ``tool_audit_log`` record proposals and validation outcomes,
  not just successful results.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Must equal Settings.embedding_dim. verify_dimension() enforces it at startup;
# changing it is a migration plus a full re-ingest (see core/embedder.py).
EMBEDDING_DIM = 384

JSONType = JSONB().with_variant(JSON(), "sqlite")

TASK_STATUSES = ("open", "in_progress", "done", "cancelled")
TASK_PRIORITIES = ("low", "medium", "high", "urgent")
MEMORY_TYPES = ("preference", "fact")
MESSAGE_ROLES = ("user", "assistant", "system")
DOCUMENT_STATUSES = ("uploaded", "ingesting", "ready", "failed")


def in_clause(column: str, allowed: tuple[str, ...]) -> str:
    """``"status IN ('open','done')"`` -- keeps constraints and the Python
    tuples above from drifting apart."""
    values = ",".join(f"'{v}'" for v in allowed)
    return f"{column} IN ({values})"


class Base(DeclarativeBase):
    pass


def _pk() -> Mapped[uuid.UUID]:
    return mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)


def _created_at() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = _pk()
    email: Mapped[str] = mapped_column(String(320), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    display_name: Mapped[str | None] = mapped_column(String(120))
    timezone: Mapped[str] = mapped_column(String(64), nullable=False, default="Asia/Kolkata")
    created_at: Mapped[datetime] = _created_at()


class Session(Base):
    """One conversation. Short-term memory is scoped to a session."""

    __tablename__ = "sessions"

    id: Mapped[uuid.UUID] = _pk()
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    title: Mapped[str | None] = mapped_column(String(200))
    timezone: Mapped[str] = mapped_column(String(64), nullable=False, default="Asia/Kolkata")
    # Running summary of turns that have fallen out of the sliding window
    # (Section 6). Written by the summarisation step, which is its own prompt.
    rolling_summary: Mapped[str | None] = mapped_column(Text)
    salient_entities: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    created_at: Mapped[datetime] = _created_at()
    last_active_at: Mapped[datetime] = _created_at()

    messages: Mapped[list[Message]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[uuid.UUID] = _pk()
    session_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    request_id: Mapped[str | None] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = _created_at()

    session: Mapped[Session] = relationship(back_populates="messages")

    __table_args__ = (
        CheckConstraint(in_clause("role", MESSAGE_ROLES), name="ck_messages_role"),
        UniqueConstraint("session_id", "turn_index", name="uq_messages_session_turn"),
    )


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = _pk()
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    suffix: Mapped[str] = mapped_column(String(16), nullable=False)
    byte_size: Mapped[int] = mapped_column(Integer, nullable=False)
    page_count: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="uploaded")
    error: Mapped[str | None] = mapped_column(Text)
    stored_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = _created_at()

    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )

    __table_args__ = (
        CheckConstraint(in_clause("status", DOCUMENT_STATUSES), name="ck_doc_status"),
        UniqueConstraint("user_id", "sha256", name="uq_documents_user_sha"),
    )


class Chunk(Base):
    """A retrievable passage. ``page_number`` is what a citation shows."""

    __tablename__ = "chunks"

    id: Mapped[uuid.UUID] = _pk()
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    page_number: Mapped[int | None] = mapped_column(Integer)
    section_heading: Mapped[str | None] = mapped_column(String(512))
    token_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM))
    created_at: Mapped[datetime] = _created_at()

    document: Mapped[Document] = relationship(back_populates="chunks")

    __table_args__ = (UniqueConstraint("document_id", "ordinal", name="uq_chunks_doc_ordinal"),)


class Task(Base):
    __tablename__ = "tasks"

    id: Mapped[uuid.UUID] = _pk()
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    notes: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="open")
    priority: Mapped[str] = mapped_column(String(16), nullable=False, default="medium")
    due_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Provenance: which document/chunk this task was extracted from. Makes a
    # created task auditable back to its evidence.
    source_document_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("documents.id", ondelete="SET NULL")
    )
    source_chunk_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("chunks.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = _created_at()
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    __table_args__ = (
        CheckConstraint(in_clause("status", TASK_STATUSES), name="ck_tasks_status"),
        CheckConstraint(in_clause("priority", TASK_PRIORITIES), name="ck_tasks_priority"),
        Index("ix_tasks_user_status_due", "user_id", "status", "due_at"),
    )


class Reminder(Base):
    __tablename__ = "reminders"

    id: Mapped[uuid.UUID] = _pk()
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    task_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    remind_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    delivered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (
        # The worker claims due rows with FOR UPDATE SKIP LOCKED over this.
        Index("ix_reminders_due", "remind_at", "delivered_at"),
    )


class LongTermMemory(Base):
    """Section 6. Written only through the write policy, with provenance."""

    __tablename__ = "long_term_memories"

    id: Mapped[uuid.UUID] = _pk()
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    mem_type: Mapped[str] = mapped_column(String(16), nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM))
    source_session_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("sessions.id", ondelete="SET NULL")
    )
    source_message_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("messages.id", ondelete="SET NULL")
    )
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    created_at: Mapped[datetime] = _created_at()
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (CheckConstraint(in_clause("mem_type", MEMORY_TYPES), name="ck_ltm_type"),)


class ToolAuditLog(Base):
    """Section 8: every proposal, its validation outcome, and its result.

    Rejected proposals are recorded too -- a validator that blocks a bad call
    is a result worth measuring, not a non-event.
    """

    __tablename__ = "tool_audit_log"

    id: Mapped[uuid.UUID] = _pk()
    request_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    agent: Mapped[str] = mapped_column(String(32), nullable=False)
    tool_name: Mapped[str] = mapped_column(String(64), nullable=False)
    proposed_args: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    validation_ok: Mapped[bool] = mapped_column(Boolean, nullable=False)
    validation_error: Mapped[str | None] = mapped_column(Text)
    executed_args: Mapped[dict[str, Any] | None] = mapped_column(JSONType)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONType)
    error: Mapped[str | None] = mapped_column(Text)
    idempotency_key: Mapped[str | None] = mapped_column(String(128))
    latency_ms: Mapped[float | None] = mapped_column(Float)
    proposed_at: Mapped[datetime] = _created_at()
    executed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        # Section 8: "a retry cannot create duplicates".
        UniqueConstraint("user_id", "idempotency_key", name="uq_audit_user_idem"),
    )


class Trace(Base):
    """Section 4.3/15: one row per request; the response's full provenance."""

    __tablename__ = "traces"

    id: Mapped[uuid.UUID] = _pk()
    request_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"), index=True
    )
    message_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("messages.id", ondelete="SET NULL")
    )
    events: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, nullable=False, default=list)
    # Full settings snapshot, so a number can be traced to the config that produced it.
    config_snapshot: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    total_latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = _created_at()


class EvalRun(Base):
    """Section 12: one row per harness run, so every reported number is traceable."""

    __tablename__ = "eval_runs"

    id: Mapped[uuid.UUID] = _pk()
    run_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    suite: Mapped[str] = mapped_column(String(64), nullable=False)
    ablation_name: Mapped[str] = mapped_column(String(64), nullable=False, default="full")
    config_snapshot: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    scenario_results: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONType, nullable=False, default=list
    )
    model_routes: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    git_sha: Mapped[str | None] = mapped_column(String(40))
    seed: Mapped[int | None] = mapped_column(Integer)
    started_at: Mapped[datetime] = _created_at()
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


ALL_TABLES = (
    User,
    Session,
    Message,
    Document,
    Chunk,
    Task,
    Reminder,
    LongTermMemory,
    ToolAuditLog,
    Trace,
    EvalRun,
)
