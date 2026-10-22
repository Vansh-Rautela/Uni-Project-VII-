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
from collections.abc import Awaitable, Callable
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
    ReminderRepository,
    TaskRepository,
)
from app.rag.retrieval import Retriever
from app.tools.registry import allowed_tools, is_implemented
from app.tools.schemas import (
    INPUT_SCHEMAS,
    STATE_CHANGING,
    ChunkCitation,
    CompareDocumentsInput,
    CompareDocumentsOutput,
    CreateTaskInput,
    DocumentExcerpt,
    ListTasksInput,
    ListTasksOutput,
    ReminderOutput,
    SearchDocumentsInput,
    SearchDocumentsOutput,
    SetReminderInput,
    TaskOutput,
    TaskStatsInput,
    TaskStatsOutput,
    ToolName,
    ToolProposal,
    ToolResult,
    UpdateTaskInput,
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
        reminders: ReminderRepository | None = None,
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
        self._reminders = reminders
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
        handlers: dict[ToolName, Callable[[Any], Awaitable[dict[str, Any]]]] = {
            ToolName.CREATE_TASK: self._create_task,
            ToolName.UPDATE_TASK: self._update_task,
            ToolName.LIST_TASKS: self._list_tasks,
            ToolName.SET_REMINDER: self._set_reminder,
            ToolName.SEARCH_DOCUMENTS: self._search_documents,
            ToolName.COMPARE_DOCUMENTS: self._compare_documents,
            ToolName.TASK_STATS: self._task_stats,
        }
        handler = handlers.get(tool)
        if handler is None:  # pragma: no cover - registry keeps these in step
            raise NotImplementedError(f"{tool.value} has no implementation")
        return await handler(parsed)

    @staticmethod
    def _task_output(task: Any) -> TaskOutput:
        return TaskOutput(
            task_id=task.id,
            title=task.title,
            status=task.status,
            priority=task.priority,
            due_at=task.due_at,
            notes=task.notes,
            source_document_id=task.source_document_id,
            source_chunk_id=task.source_chunk_id,
        )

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
        return self._task_output(task).model_dump(mode="json")

    async def _update_task(self, data: UpdateTaskInput) -> dict[str, Any]:
        task = await self._tasks.update(
            self.user_id,
            data.task_id,
            title=data.title,
            status=data.status,
            priority=data.priority,
            due_at=data.due_at,
            notes=data.notes,
        )
        if task is None:
            # Not an exception: a model guessing an id is an ordinary wrong
            # answer, and the response node must be able to say so plainly.
            raise LookupError(f"no task {data.task_id} belongs to you")
        return self._task_output(task).model_dump(mode="json")

    async def _list_tasks(self, data: ListTasksInput) -> dict[str, Any]:
        tasks = await self._tasks.list_all(
            self.user_id,
            status=data.status,
            due_before=data.due_before,
            limit=data.limit,
        )
        rows = [self._task_output(t) for t in tasks]
        return ListTasksOutput(tasks=rows, count=len(rows)).model_dump(mode="json")

    async def _set_reminder(self, data: SetReminderInput) -> dict[str, Any]:
        if self._reminders is None:  # pragma: no cover - wired in deps
            raise RuntimeError("no reminder repository is available")
        task = await self._tasks.get(self.user_id, data.task_id)
        if task is None:
            raise LookupError(f"no task {data.task_id} belongs to you")
        reminder = await self._reminders.create(self.user_id, data.task_id, data.remind_at)
        return ReminderOutput(
            reminder_id=reminder.id,
            task_id=reminder.task_id,
            remind_at=reminder.remind_at,
        ).model_dump(mode="json")

    async def _task_stats(self, data: TaskStatsInput) -> dict[str, Any]:
        now = datetime.now(UTC)
        buckets = await self._tasks.stats(self.user_id, data.metric, now)
        if data.status is not None and data.metric == "count_by_status":
            buckets = {k: v for k, v in buckets.items() if k == data.status}
        return TaskStatsOutput(
            metric=data.metric,
            buckets=buckets,
            total=sum(buckets.values()),
            as_of=now,
        ).model_dump(mode="json")

    async def _compare_documents(self, data: CompareDocumentsInput) -> dict[str, Any]:
        """Retrieve aligned passages from two documents.

        The tool returns evidence from each side; the Analysis agent writes
        the comparison. Keeping those apart means a stated difference can
        always be traced back to the passages it came from.
        """
        if self._embedder is None:
            raise RuntimeError("no embedder is loaded; document comparison is unavailable")
        aspect = data.aspect or "the main terms and obligations"
        sides = []
        for document_id in (data.doc_a, data.doc_b):
            document = await self._documents.get(self.user_id, document_id)
            if document is None:
                raise LookupError(f"no document {document_id} belongs to you")
            retriever = Retriever(
                self._chunks,
                self._documents,
                self._embedder,
                self._settings,
                judge=None,  # sufficiency is judged over the pair, below
                reranker=self._reranker,
            )
            found = await retriever.search(self.user_id, aspect, k=3, document_ids=[document_id])
            sides.append(
                DocumentExcerpt(
                    document_id=document.id,
                    document_name=document.filename,
                    passages=[
                        ChunkCitation(
                            chunk_id=c.chunk_id,
                            document_id=c.document_id,
                            document_name=c.document_name,
                            page_number=c.page_number,
                            section_heading=c.section_heading,
                            score=c.score,
                            text=c.text,
                        )
                        for c in found.chunks
                    ],
                )
            )
        left, right = sides
        # A comparison needs evidence on *both* sides. One-sided evidence
        # invites the model to invent the other half.
        sufficient = bool(left.passages) and bool(right.passages)
        reason = (
            "passages retrieved from both documents"
            if sufficient
            else "one or both documents yielded no passage for this aspect"
        )
        return CompareDocumentsOutput(
            aspect=aspect,
            left=left,
            right=right,
            evidence_sufficient=sufficient,
            reason=reason,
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
