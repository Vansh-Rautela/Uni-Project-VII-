"""FastAPI application factory.

Lifecycle role: the entry point. Owns process-wide singletons (LLM registry,
embedder) and stamps every request with a ``request_id`` so logs, the trace
row and the tool audit log can be joined.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import Response

from app.api import auth, chat, documents, health, tasks
from app.core.config import get_settings
from app.core.embedder import build_embedder
from app.core.llm.registry import LLMRegistry
from app.core.logging import configure_logging, get_logger, request_id_var

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)

    app.state.llm_registry = LLMRegistry(settings)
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
