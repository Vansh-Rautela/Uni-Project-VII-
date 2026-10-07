"""FastAPI application factory.

Lifecycle role: the entry point. Owns process-wide singletons (LLM registry,
embedder) and stamps every request with a ``request_id`` so logs, the trace
row and the tool audit log can be joined.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import Response

from app.agents.registry import build_team
from app.api import auth, chat, documents, health, tasks
from app.core.config import get_settings
from app.core.embedder import build_embedder
from app.core.llm.registry import LLMRegistry
from app.core.logging import configure_logging, get_logger, request_id_var
from app.nlp.analyzer import NLPAnalyzer
from app.nlp.models import EntityTagger, IntentClassifier
from app.rag.fusion import CrossEncoderReranker

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)

    app.state.llm_registry = LLMRegistry(settings)

    # The NLP models are loaded once per process. Loading two transformer
    # artifacts per request would dominate the latency the layer exists to
    # keep low; the wrappers load lazily on first use and degrade to the LLM
    # path if an artifact is missing.
    artifacts = Path(settings.nlp.artifacts_dir)
    app.state.intent_classifier = IntentClassifier(artifacts / "intent")
    app.state.entity_tagger = EntityTagger(artifacts / "entities")
    try:
        nlp_llm = app.state.llm_registry.for_agent("nlp")
    except Exception as exc:
        log.warning("nlp_llm_unavailable", error=str(exc))
        nlp_llm = None
    # The sufficiency judge runs on the same client as the Knowledge agent:
    # it reads the same passages, so routing it elsewhere would mean paying
    # for a second context window to answer a cheaper question.
    try:
        app.state.sufficiency_judge = app.state.llm_registry.for_agent("knowledge")
    except Exception as exc:
        log.warning("sufficiency_judge_unavailable", error=str(exc))
        app.state.sufficiency_judge = None
    app.state.reranker = CrossEncoderReranker(settings.rag.rerank_model)
    # Five agents, each already bound to its own model (D2).
    app.state.agent_team = build_team(app.state.llm_registry)

    app.state.nlp_analyzer = NLPAnalyzer(
        settings,
        classifier=app.state.intent_classifier,
        tagger=app.state.entity_tagger,
        llm=nlp_llm,
    )
    # A missing embedder is a degraded state, not a boot failure: the tool
    # layer, auth and task endpoints all work without it, and /health says so.
    try:
        app.state.embedder = build_embedder(settings.embedder, ollama_host=settings.ollama_host)
    except Exception as exc:
        log.warning("embedder_unavailable", spec=settings.embedder, error=str(exc))
        app.state.embedder = None

    log.info(
        "startup",
        env=settings.env,
        routes=app.state.llm_registry.configured_routes(),
        embedder=getattr(app.state.embedder, "name", None),
        intent_model=app.state.intent_classifier.available,
        entity_model=app.state.entity_tagger.available,
        hybrid_search=settings.ablation.rag_hybrid_search,
        rerank=settings.ablation.rag_rerank,
        agent_models=app.state.agent_team.models(),
    )
    yield
    await app.state.llm_registry.aclose()
    from app.db.session import dispose_engine

    await dispose_engine()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Conversational AI and Autonomous Agent Platform",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next) -> Response:  # type: ignore[no-untyped-def]
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        token = request_id_var.set(request_id)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["x-request-id"] = request_id
        return response

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(chat.router)
    app.include_router(documents.router)
    app.include_router(tasks.router)
    return app


app = create_app()
