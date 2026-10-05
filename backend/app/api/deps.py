"""FastAPI dependencies.

Lifecycle role: hands each request the settings, a DB session and the LLM
registry. ``user_id`` is resolved from the verified token here and nowhere
else -- Section 8 forbids taking it from model output.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.embedder import BaseEmbedder
from app.core.llm.registry import LLMRegistry
from app.db.session import get_db


def get_registry(request: Request) -> LLMRegistry:
    registry: LLMRegistry = request.app.state.llm_registry
    return registry


def get_embedder(request: Request) -> BaseEmbedder | None:
    embedder: BaseEmbedder | None = request.app.state.embedder
    return embedder


SettingsDep = Annotated[Settings, Depends(get_settings)]
DbDep = Annotated[AsyncSession, Depends(get_db)]
RegistryDep = Annotated[LLMRegistry, Depends(get_registry)]
EmbedderDep = Annotated[BaseEmbedder | None, Depends(get_embedder)]
