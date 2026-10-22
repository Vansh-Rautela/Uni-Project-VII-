"""The chat endpoint: one request through the full lifecycle.

Lifecycle role: assembles dependencies, runs the graph, and persists both the
turn and its trace. The trace is written for *every* request, including failed
ones -- a response you cannot reconstruct is a response you cannot defend.
"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, HTTPException

from app.api.auth import CurrentUser
from app.api.deps import (
    AnalyzerDep,
    DbDep,
    EmbedderDep,
    JudgeDep,
    RegistryDep,
    RerankerDep,
    SettingsDep,
    TeamDep,
)
from app.api.schemas import ChatRequest, ChatResponse, SessionResponse
from app.core.logging import get_logger, request_id_var
from app.db.models import Trace
from app.db.repositories import (
    AuditRepository,
    ChunkRepository,
    DocumentRepository,
    MessageRepository,
    ReminderRepository,
    SessionRepository,
    TaskRepository,
    TraceRepository,
)
from app.graph.build import run_graph
from app.graph.deps import GraphDeps
from app.graph.state import AgentState
from app.memory.long_term import LongTermMemoryStore
from app.memory.short_term import ShortTermMemory, update_salient

log = get_logger(__name__)
router = APIRouter(tags=["chat"])


@router.post("/sessions", response_model=SessionResponse, status_code=201)
async def create_session(user: CurrentUser, db: DbDep) -> SessionResponse:
    session = await SessionRepository(db).create(user.id, timezone=user.timezone)
    await db.commit()
    return SessionResponse.model_validate(session)


@router.get("/sessions", response_model=list[SessionResponse])
async def list_sessions(user: CurrentUser, db: DbDep) -> list[SessionResponse]:
    sessions = await SessionRepository(db).list_all(user.id)
    return [SessionResponse.model_validate(s) for s in sessions]


@router.post("/chat", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    user: CurrentUser,
    db: DbDep,
    settings: SettingsDep,
    registry: RegistryDep,
    embedder: EmbedderDep,
    analyzer: AnalyzerDep,
    judge: JudgeDep,
    reranker: RerankerDep,
    team: TeamDep,
) -> ChatResponse:
    sessions = SessionRepository(db)
    messages = MessageRepository(db)

    if body.session_id is None:
        session = await sessions.create(user.id, timezone=user.timezone)
    else:
        found = await sessions.get(user.id, body.session_id)
        if found is None:
            raise HTTPException(status_code=404, detail="That session does not exist.")
        session = found

    request_id = request_id_var.get() or uuid.uuid4().hex
    await messages.append(user.id, session.id, "user", body.message, request_id)

    try:
        memory_llm = registry.for_agent("memory")
    except Exception:
        memory_llm = None

    deps = GraphDeps(
        settings=settings,
        registry=registry,
        embedder=embedder,
        messages=messages,
        documents=DocumentRepository(db),
        chunks=ChunkRepository(db),
        tasks=TaskRepository(db),
        reminders=ReminderRepository(db),
        audit=AuditRepository(db),
        user_id=user.id,
        request_id=request_id,
        analyzer=analyzer,
        judge=judge,
        reranker=reranker,
        short_term=ShortTermMemory(
            window_turns=settings.memory.short_term_window_turns,
            summarise_after=settings.memory.summarise_after_turns,
        ),
        long_term=LongTermMemoryStore(db, embedder),
        memory_llm=memory_llm,
        session_row=session,
        team=team,
    )
    state = AgentState(
        request_id=request_id,
        user_id=user.id,
        session_id=session.id,
        raw_input=body.message,
    )
    final = await run_graph(deps, state)

    answer = final.final_response or "I was not able to produce an answer for that."
    assistant_message = await messages.append(user.id, session.id, "assistant", answer, request_id)
    await sessions.touch(user.id, session.id)

    # Carry this turn's entities forward as antecedents for the next one, and
    # record how much of the history the rolling summary now covers.
    tracked = dict(session.salient_entities or {})
    analysis = final.nlp_analysis
    tracked["entities"] = update_salient(
        tracked.get("entities", []),
        analysis.entities if analysis else [],
        turn_index=assistant_message.turn_index,
    )
    summary_event = next((e for e in final.trace if e.stage == "memory-read"), None)
    if summary_event is not None and summary_event.detail.get("summarised_turns") is not None:
        tracked["summarised_turns"] = summary_event.detail["summarised_turns"]
    session.salient_entities = tracked
    if final.rolling_summary:
        session.rolling_summary = final.rolling_summary

    await TraceRepository(db).save(
        Trace(
            request_id=request_id,
            user_id=user.id,
            session_id=session.id,
            message_id=assistant_message.id,
            events=[e.model_dump(mode="json") for e in final.trace],
            config_snapshot=_config_snapshot(settings, registry, embedder, final),
            total_latency_ms=final.total_latency_ms,
            total_input_tokens=final.total_input_tokens,
            total_output_tokens=final.total_output_tokens,
        )
    )
    await db.commit()

    declined = bool(final.knowledge_result and not final.knowledge_result.evidence_sufficient)
    log.info(
        "chat_completed",
        session_id=str(session.id),
        declined=declined,
        latency_ms=round(final.total_latency_ms, 1),
        tools=[r.tool for r in final.tool_results],
    )
    return ChatResponse(
        request_id=request_id,
        session_id=session.id,
        response=answer,
        citations=final.citations,
        clarification_question=final.clarification_question,
        declined=declined,
        trace_url=f"/traces/{request_id}",
    )


def _config_snapshot(
    settings: Any, registry: Any, embedder: Any, state: AgentState
) -> dict[str, Any]:
    """What produced this response. Stored so a number is always traceable."""
    return {
        "routes": registry.configured_routes(),
        "embedder": getattr(embedder, "name", None),
        "ablation": settings.ablation.model_dump(),
        "ablation_diff": settings.ablation.diff_from_full(),
        "rag": settings.rag.model_dump(),
        "nlp_source": state.nlp_analysis.source if state.nlp_analysis else None,
        "nlp_intent_variant": settings.ablation.nlp_intent_variant,
        "nlp_entity_variant": settings.ablation.nlp_entity_variant,
        "agent_models": registry.configured_routes(),
        "seed": settings.seed,
    }
