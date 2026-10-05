"""full-text index on chunks for hybrid search

Revision ID: d2ee58bd5897
Revises: baf13a220a69
Create Date: 2026-10-06 00:10:29.660041

"""
from typing import Sequence, Union

from alembic import op
import pgvector.sqlalchemy
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'd2ee58bd5897'
down_revision: Union[str, Sequence[str], None] = 'baf13a220a69'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add a GIN index over chunk text for lexical search.

    Hybrid retrieval needs a lexical leg because embeddings are weakest
    exactly where documents are most specific: a clause number, a party name,
    an amount. "Section 4.2" and "Schedule A" are near-invisible to a
    sentence embedder and unmissable to full-text search.

    The expression is indexed rather than a stored tsvector column: the text
    never changes after ingestion, so there is nothing to keep in sync, and
    the index must match the query expression exactly to be used.
    """
    op.execute(
        "CREATE INDEX ix_chunks_text_fts ON chunks "
        "USING gin (to_tsvector('english', text))"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_chunks_text_fts")
