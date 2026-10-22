"""Everything the graph nodes need, assembled once per request.

Lifecycle role: keeps nodes as functions of state. Nodes close over a
``GraphDeps`` rather than reaching for globals, which is what lets a test
swap in a ``FakeLLM`` and an in-memory embedder without touching node code.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from app.core.config import Settings
from app.core.embedder import BaseEmbedder
from app.core.llm.registry import LLMRegistry
from app.db.repositories import (
    AuditRepository,
    ChunkRepository,
    DocumentRepository,
    MessageRepository,
    ReminderRepository,
    TaskRepository,
)
from app.nlp.analyzer import NLPAnalyzer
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
    #: Built once per process and injected, because loading two transformer
    #: artifacts per request would dominate the latency the layer exists to
    #: keep low.
    analyzer: NLPAnalyzer | None = None
    #: The sufficiency judge and the reranker are process-wide singletons for
    #: the same reason the NLP models are: loading them per request would
    #: dominate the latency they exist to improve.
    judge: Any = None
    reranker: Any = None
    #: Short-term assembly, long-term store, and the client used for
    #: summarisation and memory extraction.
    short_term: Any = None
    long_term: Any = None
    memory_llm: Any = None
    session_row: Any = None
    #: The five agents, each already bound to its own model.
    team: Any = None
    #: Reminder writes. Optional so a harness can run without the worker.
    reminders: ReminderRepository | None = None

    def executor(self) -> ToolExecutor:
        return ToolExecutor(
            user_id=self.user_id,
            request_id=self.request_id,
            tasks=self.tasks,
            reminders=self.reminders,
            documents=self.documents,
            chunks=self.chunks,
            audit=self.audit,
            embedder=self.embedder,
            settings=self.settings,
            judge=self.judge,
            reranker=self.reranker,
        )
