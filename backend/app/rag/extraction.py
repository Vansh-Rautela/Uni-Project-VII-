"""Text extraction with page numbers preserved.

Lifecycle role: the first step of ingestion. Page numbers are kept because a
citation that cannot be located in the source document is not a citation.

Phase 1 handles plain text and Markdown. PDF and DOCX arrive in Phase 4;
``extract`` raises a clear ``UnsupportedDocument`` for them rather than
silently producing empty text.
"""

from __future__ import annotations

from pathlib import Path

from app.rag.chunking import Page

TEXT_SUFFIXES = {".txt", ".md", ".markdown"}
PLANNED_SUFFIXES = {".pdf", ".docx"}


class UnsupportedDocument(Exception):
    pass


def extract_text(path: Path, suffix: str) -> list[Page]:
    """A plain-text document is one page; page breaks come with PDFs."""
    if suffix.lower() in TEXT_SUFFIXES:
        return [Page(number=1, text=path.read_text(encoding="utf-8", errors="replace"))]
    if suffix.lower() in PLANNED_SUFFIXES:
        raise UnsupportedDocument(
            f"{suffix} ingestion arrives in phase 4; upload .txt or .md for now"
        )
    raise UnsupportedDocument(f"unsupported file type {suffix!r}")


def supported_suffixes() -> set[str]:
    return set(TEXT_SUFFIXES)
