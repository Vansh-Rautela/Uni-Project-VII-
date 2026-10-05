"""Health check.

Lifecycle role: tells the operator what the system can *actually* do right
now. It reports component-by-component and returns 200 with
``status: "degraded"`` rather than a blanket 500, because a missing hosted
provider credential is a normal local state -- Ollama and ``FakeLLM`` still
work -- and hiding that behind a failed health check would be dishonest.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel
from sqlalchemy import text

from app.api.deps import DbDep, EmbedderDep, NlpModelsDep, RegistryDep, SettingsDep
from app.db.models import EMBEDDING_DIM

router = APIRouter(tags=["health"])

ComponentStatus = Literal["ok", "degraded", "down"]


class Component(BaseModel):
    status: ComponentStatus
    detail: str | None = None
    info: dict[str, Any] = {}


class HealthResponse(BaseModel):
    status: ComponentStatus
    version: str
    components: dict[str, Component]


async def _check_database(db: DbDep) -> tuple[Component, int | None]:
    try:
        await db.execute(text("SELECT 1"))
    except Exception as exc:
        return Component(status="down", detail=f"unreachable: {exc}"), None

    extension = (
        await db.execute(text("SELECT extversion FROM pg_extension WHERE extname='vector'"))
    ).scalar()
    if extension is None:
        return (
            Component(
                status="down",
                detail="pgvector not installed; run scripts/db.sh setup",
            ),
            None,
        )
    revision = (await db.execute(text("SELECT version_num FROM alembic_version"))).scalar()
    column_dim = (
        await db.execute(
            text(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
            )
        )
    ).scalar()
    return (
        Component(
            status="ok",
            info={
                "pgvector": extension,
                "migration": revision,
                "chunks_embedding_dim": column_dim,
            },
        ),
        column_dim,
    )


@router.get("/health", response_model=HealthResponse)
async def health(
    db: DbDep,
    settings: SettingsDep,
    registry: RegistryDep,
    embedder: EmbedderDep,
    nlp_models: NlpModelsDep,
) -> HealthResponse:
    components: dict[str, Component] = {}

    db_component, column_dim = await _check_database(db)
    components["database"] = db_component

    # Embedder: a dimension mismatch silently corrupts every retrieval number,
    # so it is reported as "down", not a warning.
    if embedder is None:
        components["embedder"] = Component(
            status="degraded",
            detail=f"not loaded: {settings.embedder}; install the [ml] extra or use ollama/hashing",
        )
    elif embedder.dim != EMBEDDING_DIM or (column_dim is not None and column_dim != embedder.dim):
        components["embedder"] = Component(
            status="down",
            detail=(
                f"{embedder.name} is {embedder.dim}-d but chunks.embedding is "
                f"{column_dim or EMBEDDING_DIM}-d; re-ingest is required"
            ),
        )
    else:
        components["embedder"] = Component(
            status="ok", info={"name": embedder.name, "dim": embedder.dim}
        )

    # LLM providers: local Ollama alone is a working configuration.
    credentials = registry.credential_status()
    routes = registry.configured_routes()
    usable = {spec.split(":", 1)[0] for spec in routes.values()}
    unusable = sorted(p for p in usable if not credentials.get(p, False))
    components["llm"] = Component(
        status="degraded" if unusable else "ok",
        detail=(f"no credentials for: {', '.join(unusable)}" if unusable else None),
        info={"routes": routes, "credentials": credentials},
    )

    # NLP: a missing artifact is degraded, not down -- the layer falls back
    # to the LLM path and the trace records that it did.
    classifier, tagger = nlp_models
    loaded = {
        "intent": bool(classifier and classifier.available),
        "entities": bool(tagger and tagger.available),
    }
    missing = [name for name, ok in loaded.items() if not ok]
    info: dict[str, Any] = {
        "loaded": loaded,
        "intent_variant": settings.ablation.nlp_intent_variant,
        "entity_variant": settings.ablation.nlp_entity_variant,
        "hybrid_threshold": settings.nlp.hybrid_confidence_threshold,
    }
    for name, model in (("intent", classifier), ("entities", tagger)):
        manifest = model.manifest if model else None
        if manifest:
            info[f"{name}_test_score"] = manifest["metrics"]["test"].get("macro_f1") or manifest[
                "metrics"
            ]["test"].get("f1")
            info[f"{name}_trained_at"] = manifest.get("trained_at", "")[:19]
    components["nlp"] = Component(
        status="degraded" if missing else "ok",
        detail=(f"not trained: {', '.join(missing)}; run `make train-nlp`" if missing else None),
        info=info,
    )

    statuses = [c.status for c in components.values()]
    overall: ComponentStatus = (
        "down" if "down" in statuses else "degraded" if "degraded" in statuses else "ok"
    )
    return HealthResponse(status=overall, version="0.1.0", components=components)
