"""Document upload, listing and deletion."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.api.auth import CurrentUser
from app.api.deps import DbDep, EmbedderDep, SettingsDep
from app.api.schemas import DocumentResponse, UploadResponse
from app.core.config import REPO_ROOT
from app.db.repositories import ChunkRepository, DocumentRepository
from app.rag.extraction import UnsupportedDocument
from app.rag.ingestion import IngestionService, UploadRejected

router = APIRouter(prefix="/documents", tags=["documents"])

STORAGE_DIR = REPO_ROOT / "var" / "documents"


@router.post("", response_model=UploadResponse, status_code=201)
async def upload(
    user: CurrentUser,
    db: DbDep,
    settings: SettingsDep,
    embedder: EmbedderDep,
    file: UploadFile = File(...),
) -> UploadResponse:
    if embedder is None:
        raise HTTPException(
            status_code=503,
            detail="No embedding model is loaded, so documents cannot be indexed.",
        )
    content = await file.read()
    service = IngestionService(
        DocumentRepository(db), ChunkRepository(db), embedder, settings, STORAGE_DIR
    )
    try:
        document, chunks = await service.ingest(user.id, file.filename or "upload", content)
    except UploadRejected as exc:
        await db.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except UnsupportedDocument as exc:
        await db.commit()  # keep the failed document row and its error
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    await db.commit()
    return UploadResponse(document=DocumentResponse.model_validate(document), chunks=chunks)


@router.get("", response_model=list[DocumentResponse])
async def list_documents(user: CurrentUser, db: DbDep) -> list[DocumentResponse]:
    documents = await DocumentRepository(db).list_all(user.id)
    return [DocumentResponse.model_validate(d) for d in documents]


@router.delete("/{document_id}", status_code=204)
async def delete_document(document_id: uuid.UUID, user: CurrentUser, db: DbDep) -> None:
    repo = DocumentRepository(db)
    document = await repo.get(user.id, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="That document does not exist.")
    stored = Path(document.stored_path)
    await repo.delete(user.id, document_id)
    await db.commit()
    await asyncio.to_thread(stored.unlink, True)
