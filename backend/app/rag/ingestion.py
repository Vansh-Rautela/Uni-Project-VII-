"""Ingestion: upload -> extract -> chunk -> embed -> store.

Lifecycle role: everything retrieval depends on. Runs inline (documents in
this project are small); a queue would be the Phase 4 change if it stops
being fast enough.
"""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from pathlib import Path

from app.core.config import Settings
from app.core.embedder import BaseEmbedder
from app.core.logging import get_logger
from app.db.models import Chunk, Document
from app.db.repositories import ChunkRepository, DocumentRepository
from app.rag.chunking import chunk_pages
from app.rag.extraction import UnsupportedDocument, extract

log = get_logger(__name__)


class UploadRejected(Exception):
    """Upload failed a limit or type check before anything was stored."""


class IngestionService:
    def __init__(
        self,
        documents: DocumentRepository,
        chunks: ChunkRepository,
        embedder: BaseEmbedder,
        settings: Settings,
        storage_dir: Path,
    ) -> None:
        self._documents = documents
        self._chunks = chunks
        self._embedder = embedder
        self._settings = settings
        self._storage = storage_dir

    async def ingest(
        self, user_id: uuid.UUID, filename: str, content: bytes
    ) -> tuple[Document, int]:
        rag = self._settings.rag
        suffix = Path(filename).suffix.lower()

        if suffix not in rag.allowed_upload_suffixes:
            raise UploadRejected(
                f"{suffix or 'that file type'} is not accepted. "
                f"Allowed: {', '.join(rag.allowed_upload_suffixes)}"
            )
        if len(content) > rag.max_upload_bytes:
            raise UploadRejected(
                f"File is {len(content) / 1e6:.1f} MB; the limit is "
                f"{rag.max_upload_bytes / 1e6:.0f} MB"
            )

        sha = hashlib.sha256(content).hexdigest()
        if existing := await self._documents.by_sha(user_id, sha):
            raise UploadRejected(f"Already uploaded as {existing.filename!r}")

        user_dir = self._storage / str(user_id)
        await asyncio.to_thread(user_dir.mkdir, parents=True, exist_ok=True)
        stored = user_dir / f"{sha[:16]}{suffix}"
        await asyncio.to_thread(stored.write_bytes, content)

        document = await self._documents.create(
            user_id,
            filename=filename,
            suffix=suffix,
            byte_size=len(content),
            sha256=sha,
            stored_path=str(stored),
            status="ingesting",
        )

        try:
            extraction = await asyncio.to_thread(extract, stored, suffix)
            pages = extraction.pages
            text_chunks = chunk_pages(
                pages,
                chunk_tokens=rag.chunk_tokens,
                overlap_tokens=rag.chunk_overlap_tokens,
            )
            if not text_chunks:
                raise UnsupportedDocument("no extractable text found")

            vectors = await self._embedder.embed([c.text for c in text_chunks])
            await self._chunks.bulk_add(
                [
                    Chunk(
                        document_id=document.id,
                        user_id=user_id,
                        ordinal=tc.ordinal,
                        text=tc.text,
                        page_number=tc.page_number,
                        section_heading=tc.section_heading,
                        token_count=tc.token_count,
                        embedding=vector,
                    )
                    for tc, vector in zip(text_chunks, vectors, strict=True)
                ]
            )
            await self._documents.set_status(user_id, document.id, "ready")
            document.status = "ready"
            document.page_count = len(pages)
            # A page that yielded no text is usually a scan. Reporting it is
            # the difference between "this document has no clause about X" and
            # "we could not read the page that clause is on".
            if extraction.empty_pages:
                document.error = (
                    f"{len(extraction.empty_pages)} of {len(pages)} page(s) had no "
                    "extractable text (likely scanned); their content is not searchable"
                )
                await self._documents.set_status(user_id, document.id, "ready", document.error)
            log.info(
                "document_ingested",
                document_id=str(document.id),
                chunks=len(text_chunks),
                pages=len(pages),
                synthetic_pages=extraction.synthetic_pages,
                empty_pages=len(extraction.empty_pages),
            )
            return document, len(text_chunks)
        except Exception as exc:
            await self._documents.set_status(user_id, document.id, "failed", str(exc))
            document.status = "failed"
            document.error = str(exc)
            log.warning("ingestion_failed", document_id=str(document.id), error=str(exc))
            raise
