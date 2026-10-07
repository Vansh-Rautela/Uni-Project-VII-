"""FastAPI dependencies.

Lifecycle role: hands each request the settings, a DB session and the LLM
registry. ``user_id`` is resolved from the verified token here and nowhere
else -- Section 8 forbids taking it from model output.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.embedder import BaseEmbedder
from app.core.llm.registry import LLMRegistry
from app.db.session import get_db
from app.nlp.analyzer import NLPAnalyzer


def get_registry(request: Request) -> LLMRegistry:
    registry: LLMRegistry = request.app.state.llm_registry
    return registry


def get_embedder(request: Request) -> BaseEmbedder | None:
    embedder: BaseEmbedder | None = request.app.state.embedder
    return embedder


def get_analyzer(request: Request) -> NLPAnalyzer | None:
    analyzer: NLPAnalyzer | None = getattr(request.app.state, "nlp_analyzer", None)
    return analyzer


def get_judge(request: Request) -> Any:
    return getattr(request.app.state, "sufficiency_judge", None)


def get_reranker(request: Request) -> Any:
    return getattr(request.app.state, "reranker", None)


def get_team(request: Request) -> Any:
    return getattr(request.app.state, "agent_team", None)


def get_nlp_models(request: Request) -> tuple[Any, Any]:
    """The two fine-tuned wrappers, for /health to report on."""
    return (
        getattr(request.app.state, "intent_classifier", None),
        getattr(request.app.state, "entity_tagger", None),
    )


AnalyzerDep = Annotated["NLPAnalyzer | None", Depends(get_analyzer)]
JudgeDep = Annotated[Any, Depends(get_judge)]
RerankerDep = Annotated[Any, Depends(get_reranker)]
TeamDep = Annotated[Any, Depends(get_team)]
NlpModelsDep = Annotated[tuple[Any, Any], Depends(get_nlp_models)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
DbDep = Annotated[AsyncSession, Depends(get_db)]
RegistryDep = Annotated[LLMRegistry, Depends(get_registry)]
EmbedderDep = Annotated[BaseEmbedder | None, Depends(get_embedder)]
