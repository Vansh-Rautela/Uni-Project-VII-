"""Task and trace reads.

Tasks are created only through the tool layer, never through a write endpoint
-- that is what makes every task auditable back to the proposal that produced
it (D4).
"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, HTTPException

from app.agents.contracts import VerificationReport
from app.api.auth import CurrentUser
from app.api.deps import DbDep
from app.api.schemas import MemoryResponse, TaskResponse, TraceResponse
from app.db.repositories import AuditRepository, MemoryRepository, TaskRepository, TraceRepository
from app.graph.state import TraceEvent

router = APIRouter(tags=["workspace"])


@router.get("/tasks", response_model=list[TaskResponse])
async def list_tasks(user: CurrentUser, db: DbDep, status: str | None = None) -> list[TaskResponse]:
    tasks = await TaskRepository(db).list_all(user.id, status=status)
    return [TaskResponse.model_validate(t) for t in tasks]


@router.get("/memories", response_model=list[MemoryResponse])
async def list_memories(user: CurrentUser, db: DbDep) -> list[MemoryResponse]:
    """Everything the system has stored about this user, with provenance.

    Section 6 requires memories be user-viewable and deletable. A store the
    user cannot inspect is one they cannot correct.
    """
    memories = await MemoryRepository(db).list_all(user.id)
    return [MemoryResponse.model_validate(m) for m in memories]


@router.delete("/memories/{memory_id}", status_code=204)
async def forget_one(memory_id: uuid.UUID, user: CurrentUser, db: DbDep) -> None:
    """Delete a single memory. Section 6: the user controls what is kept."""
    if not await MemoryRepository(db).delete(user.id, memory_id):
        raise HTTPException(status_code=404, detail="No such memory.")
    await db.commit()


@router.delete("/memories", status_code=200)
async def forget_everything(user: CurrentUser, db: DbDep) -> dict[str, int]:
    """Forget everything. Deliberately one call, not a per-item loop: a user
    who wants this wants it to be easy."""
    deleted = await MemoryRepository(db).delete_all(user.id)
    await db.commit()
    return {"deleted": deleted}


#: The verify node writes "ok" for a passing report, because a trace stage
#: reads as ok/skipped/error. Mapping back keeps the four-valued status the
#: contract promises: "not_run" must never be rendered as a pass.
_VERIFY_STATUS = {"ok": "pass", "skipped": "not_run", "stub": "not_run"}


def _verification_from(events: list[TraceEvent]) -> VerificationReport | None:
    """Rebuild the report from what the verify stage recorded.

    Nothing is inferred: every field below was written by the node. Without
    this the schema promised a report the endpoint never filled, so the trace
    view could not show whether a response had been checked.
    """
    event = next((e for e in events if e.stage == "verify"), None)
    if event is None:
        return None
    detail = event.detail or {}
    summary = event.summary or ""
    return VerificationReport(
        status=_VERIFY_STATUS.get(event.status, event.status),
        action_checks=[str(line) for line in detail.get("action_checks", [])],
        grounded=bool(detail.get("grounded", False)),
        detail=summary.split(": ", 1)[-1] if ": " in summary else summary,
    )


def _routing_from(events: list[TraceEvent]) -> dict[str, Any] | None:
    event = next((e for e in events if e.stage == "route"), None)
    if event is None or not event.detail:
        return None
    return {k: v for k, v in event.detail.items() if k in {"steps", "rationale", "source"}}


@router.get("/traces/{request_id}", response_model=TraceResponse)
async def get_trace(request_id: str, user: CurrentUser, db: DbDep) -> TraceResponse:
    trace = await TraceRepository(db).get(user.id, request_id)
    if trace is None:
        raise HTTPException(status_code=404, detail="No trace for that request.")

    audit = await AuditRepository(db).for_request(user.id, request_id)
    events = [TraceEvent.model_validate(e) for e in trace.events]
    raw_input = ""
    final_response = None
    if trace.message_id is not None:
        from app.db.models import Message

        assistant = await db.get(Message, trace.message_id)
        if assistant is not None:
            final_response = assistant.content

    nlp_detail = next((e for e in events if e.stage == "nlp"), None)
    if nlp_detail is not None:
        raw_input = str(nlp_detail.detail.get("standalone_query", ""))

    return TraceResponse(
        verification_report=_verification_from(events),
        routing_plan=_routing_from(events),
        request_id=trace.request_id,
        session_id=trace.session_id,
        raw_input=raw_input,
        final_response=final_response,
        events=events,
        tool_calls=[
            {
                "tool": a.tool_name,
                "agent": a.agent,
                "proposed_args": a.proposed_args,
                "validation_ok": a.validation_ok,
                "validation_error": a.validation_error,
                "executed_args": a.executed_args,
                "result": a.result,
                "error": a.error,
                "latency_ms": a.latency_ms,
            }
            for a in audit
        ],
        config_snapshot=trace.config_snapshot,
        total_latency_ms=trace.total_latency_ms,
        total_input_tokens=trace.total_input_tokens,
        total_output_tokens=trace.total_output_tokens,
        created_at=trace.created_at,
    )
