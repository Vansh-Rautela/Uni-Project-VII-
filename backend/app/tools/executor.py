"""Validate a proposal, then deterministically execute it.

Lifecycle role: the gate between the LLM and the database (D4). The model
proposes; this module decides and acts. Nothing above it ever touches a table
directly, and no generated text is ever executed as code or SQL.

Order of checks, each producing a distinct recorded failure reason:

1. the tool exists,
2. the proposing agent is allowed to call it,
3. it is implemented in this phase,
4. the arguments contain no identity field,
5. the arguments validate against the tool's Pydantic schema,
6. a state-changing tool carries an idempotency key.

Every outcome -- including every rejection -- is written to
``tool_audit_log``. A validator that blocks a bad call is a result worth
measuring, not a non-event.
"""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError

from app.core.config import Settings
from app.core.embedder import BaseEmbedder
from app.core.logging import get_logger
from app.db.models import ToolAuditLog
from app.db.repositories import (
    AuditRepository,
    ChunkRepository,
    DocumentRepository,
    TaskRepository,
)
from app.rag.retrieval import Retriever
from app.tools.registry import allowed_tools, is_implemented
from app.tools.schemas import (
    INPUT_SCHEMAS,
    STATE_CHANGING,
    ChunkCitation,
    CreateTaskInput,
    SearchDocumentsInput,
    SearchDocumentsOutput,
    TaskOutput,
    ToolName,
    ToolProposal,
    ToolResult,
    ValidationFailure,
)

log = get_logger(__name__)

#: Fields a model must never set. Ownership comes from the verified token.
IDENTITY_FIELDS = frozenset({"user_id", "owner_id", "user", "account_id"})


class ToolExecutor:
    def __init__(
        self,
        *,
        user_id: uuid.UUID,
        request_id: str,
        tasks: TaskRepository,
        documents: DocumentRepository,
        chunks: ChunkRepository,
        audit: AuditRepository,
        embedder: BaseEmbedder | None,
        settings: Settings,
        judge: Any = None,
        reranker: Any = None,
    ) -> None:
        self.user_id = user_id
        self.request_id = request_id
        #: Set by the last search_documents call, for the trace.
        self.last_retrieval_stages: list[dict[str, Any]] = []
        self._tasks = tasks
        self._documents = documents
        self._chunks = chunks
        self._audit = audit
        self._embedder = embedder
        self._settings = settings
        self._judge = judge
        self._reranker = reranker

    async def execute(self, proposal: ToolProposal) -> ToolResult:
        started = time.perf_counter()
        agent = proposal.agent

        rejection = self._validate(proposal)
        if rejection is not None:
            failure, message = rejection
            entry = await self._audit_record(
                proposal, ok=False, validation_error=f"{failure}: {message}"
            )
            log.info(
                "tool_rejected",
                tool=proposal.tool,
                agent=agent,
                failure=str(failure),
                reason=message,
            )
            return ToolResult(
                tool=proposal.tool,
                agent=agent,
                ok=False,
                error=message,
                failure=failure,
                audit_id=entry.id,
                latency_ms=(time.perf_counter() - started) * 1000,
            )

        tool = ToolName(proposal.tool)
        parsed = INPUT_SCHEMAS[tool].model_validate(proposal.arguments)

        # A retry of an already-succeeded call returns the stored result
        # rather than creating a second row (Section 8).
        if tool in STATE_CHANGING and proposal.idempotency_key:
            prior = await self._audit.by_idempotency_key(self.user_id, proposal.idempotency_key)
            if prior is not None and prior.result is not None:
                return ToolResult(
                    tool=proposal.tool,
                    agent=agent,
                    ok=True,
                    output=prior.result,
                    audit_id=prior.id,
                    idempotent_replay=True,
                    latency_ms=(time.perf_counter() - started) * 1000,
                )

        try:
            output = await self._dispatch(tool, parsed)
        except Exception as exc:
            entry = await self._audit_record(
                proposal, ok=True, executed_args=parsed.model_dump(mode="json"), error=str(exc)
            )
            log.warning("tool_failed", tool=proposal.tool, agent=agent, error=str(exc))
            return ToolResult(
                tool=proposal.tool,
                agent=agent,
                ok=False,
                error=str(exc),
                audit_id=entry.id,
                latency_ms=(time.perf_counter() - started) * 1000,
            )

        latency_ms = (time.perf_counter() - started) * 1000
        entry = await self._audit_record(
            proposal,
            ok=True,
            executed_args=parsed.model_dump(mode="json"),
            result=output,
            latency_ms=latency_ms,
        )
        log.info("tool_executed", tool=proposal.tool, agent=agent, latency_ms=round(latency_ms, 1))
        return ToolResult(
            tool=proposal.tool,
            agent=agent,
            ok=True,
            output=output,
            audit_id=entry.id,
            latency_ms=latency_ms,
        )

    # --- validation ----------------------------------------------------

    def _validate(self, proposal: ToolProposal) -> tuple[ValidationFailure, str] | None:
        try:
            tool = ToolName(proposal.tool)
        except ValueError:
            return (
                ValidationFailure.UNKNOWN_TOOL,
                f"{proposal.tool!r} is not a tool in this system",
            )

        if tool not in allowed_tools(proposal.agent):
            return (
                ValidationFailure.NOT_ALLOWED,
                f"the {proposal.agent} agent may not call {tool.value}",
            )

        if not is_implemented(tool):
            return (
                ValidationFailure.NOT_IMPLEMENTED,
                f"{tool.value} is not implemented yet",
            )

        intruders = IDENTITY_FIELDS & set(proposal.arguments)
        if intruders:
            return (
                ValidationFailure.IDENTITY_FIELD,
                f"a tool call may not set {', '.join(sorted(intruders))}",
            )

        try:
            INPUT_SCHEMAS[tool].model_validate(proposal.arguments)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}"
                for e in exc.errors()[:4]
            )
            return (ValidationFailure.SCHEMA_INVALID, problems)

        if tool in STATE_CHANGING and not proposal.idempotency_key:
            return (
                ValidationFailure.MISSING_IDEMPOTENCY_KEY,
                f"{tool.value} changes state and needs an idempotency key",
            )
        return None

    # --- dispatch ------------------------------------------------------

    async def _dispatch(self, tool: ToolName, parsed: Any) -> dict[str, Any]:
        if tool is ToolName.CREATE_TASK:
            return await self._create_task(parsed)
        if tool is ToolName.SEARCH_DOCUMENTS:
            return await self._search_documents(parsed)
        raise NotImplementedError(f"{tool.value} has no implementation")

    async def _create_task(self, data: CreateTaskInput) -> dict[str, Any]:
        task = await self._tasks.create(
            self.user_id,
            title=data.title,
            due_at=data.due_at,
            priority=data.priority,
            notes=data.notes,
            source_document_id=data.source_document_id,
            source_chunk_id=data.source_chunk_id,
        )
        return TaskOutput(
            task_id=task.id,
            title=task.title,
            status=task.status,
            priority=task.priority,
            due_at=task.due_at,
            notes=task.notes,
            source_document_id=task.source_document_id,
            source_chunk_id=task.source_chunk_id,
        ).model_dump(mode="json")

    async def _search_documents(self, data: SearchDocumentsInput) -> dict[str, Any]:
        if self._embedder is None:
            raise RuntimeError("no embedder is loaded; document search is unavailable")
        retriever = Retriever(
            self._chunks,
            self._documents,
            self._embedder,
            self._settings,
            judge=self._judge,
            reranker=self._reranker,
        )
        result = await retriever.search(
            self.user_id, data.query, k=data.k, document_ids=data.document_ids
        )
        self.last_retrieval_stages = result.stages
        return SearchDocumentsOutput(
            query=result.query,
            chunks=[
                ChunkCitation(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    document_name=c.document_name,
                    page_number=c.page_number,
                    section_heading=c.section_heading,
                    score=round(c.score, 4),
                    text=c.text,
                )
                for c in result.chunks
            ],
            evidence_sufficient=result.sufficient,
            reason=result.reason,
        ).model_dump(mode="json")

    # --- audit ---------------------------------------------------------

    async def _audit_record(
        self,
        proposal: ToolProposal,
        *,
        ok: bool,
        validation_error: str | None = None,
        executed_args: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        latency_ms: float | None = None,
    ) -> ToolAuditLog:
        entry = ToolAuditLog(
            request_id=self.request_id,
            user_id=self.user_id,
            agent=proposal.agent,
            tool_name=proposal.tool,
            proposed_args=proposal.arguments,
            validation_ok=ok,
            validation_error=validation_error,
            executed_args=executed_args,
            result=result,
            error=error,
            # Only a successfully executed state change claims the key, so a
            # rejected proposal never blocks a corrected retry.
            idempotency_key=proposal.idempotency_key if (ok and result is not None) else None,
            latency_ms=latency_ms,
            executed_at=datetime.now(UTC) if executed_args is not None else None,
        )
        return await self._audit.record(entry)


__all__ = ["IDENTITY_FIELDS", "ToolExecutor"]
