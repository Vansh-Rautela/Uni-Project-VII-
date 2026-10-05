"""Schema invariants that Section 15's data-isolation requirement depends on.

These are structural tests: they assert the *schema* makes per-user isolation
possible. Query-level isolation gets its own tests once repositories exist
(Phase 1).
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncEngine

from app.db.models import EMBEDDING_DIM, Base

pytestmark = pytest.mark.needs_db

# Tables that are deliberately not user-scoped, with the reason.
NOT_USER_OWNED = {
    "users": "is the user",
    "eval_runs": "harness artifact, not user data",
    "alembic_version": "schema bookkeeping",
}

EXPECTED_TABLES = {
    "users",
    "sessions",
    "messages",
    "documents",
    "chunks",
    "tasks",
    "reminders",
    "long_term_memories",
    "tool_audit_log",
    "traces",
    "eval_runs",
}


async def test_every_section_10_table_exists(engine: AsyncEngine) -> None:
    async with engine.connect() as conn:
        names = set(
            (
                await conn.execute(
                    sa.text(
                        "SELECT table_name FROM information_schema.tables "
                        "WHERE table_schema='public' AND table_type='BASE TABLE'"
                    )
                )
            )
            .scalars()
            .all()
        )
    assert names >= EXPECTED_TABLES, f"missing: {EXPECTED_TABLES - names}"


async def test_every_user_owned_table_carries_user_id(engine: AsyncEngine) -> None:
    """Section 15: 'All user-owned rows carry user_id'. A table that forgets
    it cannot be filtered, so this is the structural half of isolation."""
    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                sa.text(
                    "SELECT t.table_name, c.column_name "
                    "FROM information_schema.tables t "
                    "LEFT JOIN information_schema.columns c "
                    "  ON c.table_name = t.table_name AND c.column_name = 'user_id' "
                    "WHERE t.table_schema = 'public' AND t.table_type = 'BASE TABLE'"
                )
            )
        ).all()
    missing = {name for name, column in rows if column is None} - set(NOT_USER_OWNED)
    assert not missing, f"user-owned tables without user_id: {missing}"


async def test_pgvector_is_installed(engine: AsyncEngine) -> None:
    async with engine.connect() as conn:
        version = (
            await conn.execute(
                sa.text("SELECT extversion FROM pg_extension WHERE extname='vector'")
            )
        ).scalar()
    assert version is not None, "pgvector missing; run 'make db-setup'"


async def test_embedding_columns_match_the_configured_dimension(engine: AsyncEngine) -> None:
    async with engine.connect() as conn:
        dims = (
            await conn.execute(
                sa.text(
                    "SELECT a.attrelid::regclass::text, a.atttypmod "
                    "FROM pg_attribute a "
                    "WHERE a.attname = 'embedding' AND a.attnum > 0 "
                    "AND a.attrelid::regclass::text IN ('chunks','long_term_memories')"
                )
            )
        ).all()
    assert {table: dim for table, dim in dims} == {
        "chunks": EMBEDDING_DIM,
        "long_term_memories": EMBEDDING_DIM,
    }


async def test_vector_columns_are_indexed(engine: AsyncEngine) -> None:
    async with engine.connect() as conn:
        indexes = (
            (
                await conn.execute(
                    sa.text("SELECT indexname FROM pg_indexes WHERE indexdef LIKE '%hnsw%'")
                )
            )
            .scalars()
            .all()
        )
    assert len(indexes) == 2, f"expected both vector columns indexed, got {indexes}"


async def test_idempotency_key_is_unique_per_user(engine: AsyncEngine) -> None:
    """Section 8: 'a retry cannot create duplicates'. The database enforces it,
    not the agent."""
    async with engine.connect() as conn:
        constraints = (
            (
                await conn.execute(
                    sa.text(
                        "SELECT conname FROM pg_constraint "
                        "WHERE conrelid = 'tool_audit_log'::regclass AND contype = 'u'"
                    )
                )
            )
            .scalars()
            .all()
        )
    assert "uq_audit_user_idem" in constraints


def test_models_metadata_matches_expected_table_set() -> None:
    """Catches a model added without a migration (runs without a database)."""
    assert set(Base.metadata.tables) == EXPECTED_TABLES
