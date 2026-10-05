"""Everything the graph nodes need, assembled once per request.

Lifecycle role: keeps nodes as functions of state. Nodes close over a
``GraphDeps`` rather than reaching for globals, which is what lets a test
swap in a ``FakeLLM`` and an in-memory embedder without touching node code.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from app.core.config import Settings
from app.core.embedder import BaseEmbedder
from app.core.llm.registry import LLMRegistry
from app.db.repositories import (
    AuditRepository,
    ChunkRepository,
    DocumentRepository,
    MessageRepository,
    TaskRepository,
)
from app.tools.executor import ToolExecutor


@dataclass
class GraphDeps:
    settings: Settings
    registry: LLMRegistry
    embedder: BaseEmbedder | None
    messages: MessageRepository
    documents: DocumentRepository
    chunks: ChunkRepository
    tasks: TaskRepository
    audit: AuditRepository
    user_id: uuid.UUID
    request_id: str

    def executor(self) -> ToolExecutor:
        return ToolExecutor(
            user_id=self.user_id,
            request_id=self.request_id,
            tasks=self.tasks,
            documents=self.documents,
            chunks=self.chunks,
            audit=self.audit,
            embedder=self.embedder,
            settings=self.settings,
        )
