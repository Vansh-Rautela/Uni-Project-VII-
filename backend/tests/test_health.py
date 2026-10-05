"""The health endpoint must describe reality, including partial reality.

A local setup with no hosted-provider credentials is a *working* setup --
Ollama and FakeLLM both run. Reporting that as a hard failure would be
dishonest, so the contract is: 200 with a per-component verdict, and the
overall status is the worst component.
"""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from app.core.config import Settings
from app.core.embedder import HashingEmbedder
from app.core.llm.registry import LLMRegistry

pytestmark = pytest.mark.needs_db


async def _health(client: AsyncClient) -> dict:
    response = await client.get("/health")
    assert response.status_code == 200, response.text
    return response.json()


async def test_reports_database_and_pgvector(app_client: AsyncClient) -> None:
    database = (await _health(app_client))["components"]["database"]
    assert database["status"] == "ok"
    assert database["info"]["pgvector"]
    assert database["info"]["migration"]
    assert database["info"]["chunks_embedding_dim"] == 384


async def test_local_only_setup_is_degraded_not_down(
    app_client: AsyncClient, settings: Settings
) -> None:
    """No hosted credentials is a normal local state, not an outage."""
    hosted = settings.model_copy(update={"llm_default": "anthropic:claude-opus-5"})
    app_client._transport.app.state.llm_registry = LLMRegistry(hosted)  # type: ignore[attr-defined]
    body = await _health(app_client)
    assert body["components"]["llm"]["status"] == "degraded"
    assert "anthropic" in body["components"]["llm"]["detail"]
    assert body["status"] == "degraded"


async def test_ollama_route_needs_no_credential(
    app_client: AsyncClient, settings: Settings
) -> None:
    local = settings.model_copy(update={"llm_default": "ollama:llama3.2:latest"})
    app_client._transport.app.state.llm_registry = LLMRegistry(local)  # type: ignore[attr-defined]
    body = await _health(app_client)
    assert body["components"]["llm"]["status"] == "ok"


async def test_dimension_mismatch_reports_down(app_client: AsyncClient) -> None:
    """Section 7: a wrong-width embedder silently corrupts every retrieval
    number, so it is reported as down rather than as a warning."""
    app_client._transport.app.state.embedder = HashingEmbedder(768)  # type: ignore[attr-defined]
    body = await _health(app_client)
    assert body["components"]["embedder"]["status"] == "down"
    assert "re-ingest" in body["components"]["embedder"]["detail"]
    assert body["status"] == "down"


async def test_missing_embedder_is_degraded(app_client: AsyncClient) -> None:
    app_client._transport.app.state.embedder = None  # type: ignore[attr-defined]
    body = await _health(app_client)
    assert body["components"]["embedder"]["status"] == "degraded"


async def test_request_id_is_echoed(app_client: AsyncClient) -> None:
    """Every response must be joinable to its logs and its trace row."""
    supplied = await app_client.get("/health", headers={"x-request-id": "abc123"})
    assert supplied.headers["x-request-id"] == "abc123"
    generated = await app_client.get("/health")
    assert generated.headers["x-request-id"]
