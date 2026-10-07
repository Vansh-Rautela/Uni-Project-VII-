"""Shared fixtures.

Every fixture here works with no API key and no network (Section 12). Tests
that need the local Postgres cluster are marked ``needs_db`` and skip cleanly
when it is not running.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
import sqlalchemy as sa
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine

from app.core.config import (
    REPO_ROOT,
    AblationFlags,
    NlpSettings,
    RagSettings,
    Settings,
    reset_settings_cache,
)
from app.core.embedder import HashingEmbedder
from app.core.llm.fake import FakeLLM
from app.core.llm.registry import LLMRegistry

TEST_DSN = os.environ.get("TEST_DATABASE_URL", "postgresql+psycopg://uni@127.0.0.1:5433/uni_test")


@pytest.fixture
def settings() -> Iterator[Settings]:
    """Settings with every provider pointed at ``fake`` so nothing dials out."""
    reset_settings_cache()
    yield Settings(
        env="test",
        log_json=False,
        llm_default="fake:fake-1",
        embedder="hashing:384",
        database_url=TEST_DSN,
        # HashingEmbedder matches character trigrams, not meaning, so its
        # similarities are much lower than bge-small's. The production 0.35
        # threshold is tuned for a semantic embedder; keeping it here would
        # test the fake embedder's weakness rather than the system. The
        # threshold mechanism itself is tested explicitly in test_chat_flow.
        rag=RagSettings(sufficiency_min_similarity=0.12),
        # Intent comes from FakeLLM so tests are deterministic and need no
        # trained artifact; the fine-tuned path has its own `needs_ml` tests.
        ablation=AblationFlags(nlp_intent_variant="llm"),
        # The ambiguity gate is exercised by its own tests. Raising the bar
        # here keeps the end-to-end flow tests measuring the flow rather than
        # the gate, which would otherwise short-circuit every turn whose
        # entities the (absent in CI) tagger did not extract.
        nlp=NlpSettings(ambiguity_threshold=0.99),
        _env_file=None,  # type: ignore[call-arg]
    )
    reset_settings_cache()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def registry(settings: Settings, fake_llm: FakeLLM) -> LLMRegistry:
    reg = LLMRegistry(settings)
    reg.register("fake:fake-1", fake_llm)
    return reg


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(384)


def _unique_email() -> str:
    return f"user-{uuid.uuid4().hex[:10]}@example.com"


@pytest.fixture
async def engine() -> AsyncIterator[AsyncEngine]:
    """Engine against uni_test, skipping if the local cluster is down."""
    eng = create_async_engine(TEST_DSN, poolclass=None)
    try:
        async with eng.connect() as conn:
            await conn.execute(sa.text("SELECT 1"))
    except Exception as exc:
        await eng.dispose()
        pytest.skip(f"local Postgres not available ({exc.__class__.__name__}); run 'make db-start'")
    yield eng
    await eng.dispose()


@pytest.fixture(scope="session", autouse=True)
def migrated_test_database() -> None:
    """Bring uni_test to the migration head once per session.

    Deliberately runs the real migrations rather than ``create_all``: the
    schema under test must include the pgvector extension and the HNSW
    indexes, which only the migration creates.
    """
    from sqlalchemy import create_engine

    probe = create_engine(TEST_DSN.replace("+psycopg", "+psycopg"), poolclass=None)
    try:
        with probe.connect() as conn:
            conn.execute(sa.text("SELECT 1"))
    except Exception:
        return  # no local cluster; needs_db tests skip individually
    finally:
        probe.dispose()

    from alembic import command
    from alembic.config import Config

    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "backend/app/db/migrations"))
    cfg.set_main_option("sqlalchemy.url", TEST_DSN)
    command.upgrade(cfg, "head")


@pytest.fixture
async def app_client(
    settings: Settings, engine: AsyncEngine, registry: LLMRegistry, embedder: HashingEmbedder
) -> AsyncIterator[AsyncClient]:
    """An HTTP client for an app wired entirely to the test database.

    Both ``get_settings`` *and* ``get_db`` are overridden: ``get_db`` builds
    its engine from the global settings, so overriding settings alone leaves
    requests talking to uni_dev. Harmless for a read-only health check,
    silently destructive once tests write.
    """
    from pathlib import Path

    from httpx import ASGITransport, AsyncClient
    from sqlalchemy.ext.asyncio import async_sessionmaker

    from app.agents.registry import build_team
    from app.core.config import get_settings
    from app.db.session import get_db
    from app.main import create_app
    from app.nlp.analyzer import NLPAnalyzer
    from app.nlp.models import EntityTagger, IntentClassifier

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    maker = async_sessionmaker(engine, expire_on_commit=False)

    async def _test_db() -> AsyncIterator[AsyncSession]:
        async with maker() as session:
            yield session

    app.dependency_overrides[get_db] = _test_db
    app.state.llm_registry = registry
    app.state.embedder = embedder
    # The real analyzer, wired to the fake model. The transformer wrappers
    # degrade to the LLM path when no artifact is present, which is exactly
    # what CI exercises.
    artifacts = Path(settings.nlp.artifacts_dir)
    app.state.intent_classifier = IntentClassifier(artifacts / "intent")
    app.state.entity_tagger = EntityTagger(artifacts / "entities")
    app.state.agent_team = build_team(registry)
    app.state.sufficiency_judge = registry.get("fake:fake-1")
    app.state.reranker = None
    app.state.nlp_analyzer = NLPAnalyzer(
        settings,
        classifier=app.state.intent_classifier,
        tagger=app.state.entity_tagger,
        llm=registry.get("fake:fake-1"),
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client


@pytest.fixture
async def auth(app_client: AsyncClient) -> dict[str, str]:
    """Register a fresh user and return an Authorization header for them."""
    response = await app_client.post(
        "/auth/register", json={"email": _unique_email(), "password": "correct-horse-battery"}
    )
    assert response.status_code == 201, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


@pytest.fixture
async def second_auth(app_client: AsyncClient) -> dict[str, str]:
    """A second, unrelated user -- for the isolation tests."""
    response = await app_client.post(
        "/auth/register", json={"email": _unique_email(), "password": "a-different-password"}
    )
    assert response.status_code == 201, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def route_to(*agents: str, instruction: str = "") -> Any:
    """A scripted routing decision.

    Flow tests state their routing explicitly rather than relying on a
    default. FakeLLM auto-fills a required bool as ``False``, so an unscripted
    SupervisorDecision means "no agent needed" -- which is a legitimate
    decision and must not be what a test gets by accident.
    """
    from app.agents.contracts import RoutingStep, SupervisorDecision

    return SupervisorDecision(
        needs_agents=bool(agents),
        steps=[
            RoutingStep(agent=a, instruction=instruction, reason="scripted for the test")
            for a in agents
        ],
        rationale="scripted",
    )
