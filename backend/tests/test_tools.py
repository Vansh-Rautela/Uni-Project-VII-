"""The tool layer: validation, allowlists, idempotency and audit (D4, Section 8).

These are the tests that keep "the LLM only proposes" from being a claim in a
document. Each one corresponds to a rule the executor enforces in code rather
than in a prompt.
"""

from __future__ import annotations

import uuid

import pytest
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from app.core.config import Settings
from app.core.embedder import HashingEmbedder
from app.db.repositories import (
    AuditRepository,
    ChunkRepository,
    DocumentRepository,
    TaskRepository,
    UserRepository,
)
from app.tools.executor import ToolExecutor
from app.tools.registry import AGENT_ALLOWLISTS, allowed_tools, tool_specs_for
from app.tools.schemas import STATE_CHANGING, ToolName, ToolProposal, ValidationFailure

pytestmark = pytest.mark.needs_db


@pytest.fixture
async def make_executor(engine: AsyncEngine, settings: Settings):
    maker = async_sessionmaker(engine, expire_on_commit=False)
    sessions = []

    async def build(user_id: uuid.UUID | None = None) -> tuple[ToolExecutor, uuid.UUID, object]:
        session = maker()
        sessions.append(session)
        if user_id is None:
            user = await UserRepository(session).create(f"{uuid.uuid4().hex[:10]}@example.com", "x")
            await session.commit()
            user_id = user.id
        executor = ToolExecutor(
            user_id=user_id,
            request_id=uuid.uuid4().hex,
            tasks=TaskRepository(session),
            documents=DocumentRepository(session),
            chunks=ChunkRepository(session),
            audit=AuditRepository(session),
            embedder=HashingEmbedder(384),
            settings=settings,
        )
        return executor, user_id, session

    yield build
    for session in sessions:
        await session.close()


# --- allowlists -----------------------------------------------------------


def test_supervisor_and_verification_hold_no_tools() -> None:
    """The Supervisor routes only; verification read-backs are internal
    functions, never LLM proposals (docs/DECISIONS.md #16)."""
    assert allowed_tools("supervisor") == frozenset()
    assert allowed_tools("verification") == frozenset()


def test_each_agent_sees_only_its_own_tools() -> None:
    assert allowed_tools("knowledge") == {ToolName.SEARCH_DOCUMENTS}
    assert ToolName.CREATE_TASK not in allowed_tools("knowledge")
    assert ToolName.CREATE_TASK in allowed_tools("task")


def test_monolith_exists_only_for_the_single_agent_ablation() -> None:
    assert allowed_tools("monolith") == frozenset(ToolName)


def test_an_unknown_agent_gets_nothing() -> None:
    """Fail closed: a typo in an agent name must not grant every tool."""
    assert allowed_tools("Task") == frozenset()
    assert allowed_tools("") == frozenset()


def test_an_agent_is_never_shown_a_tool_it_cannot_call() -> None:
    for agent, allowed in AGENT_ALLOWLISTS.items():
        shown = {spec.name for spec in tool_specs_for(agent)}
        assert shown <= {t.value for t in allowed}, agent


def test_tool_specs_carry_enum_constrained_schemas() -> None:
    spec = next(s for s in tool_specs_for("task") if s.name == "create_task")
    assert spec.input_schema["properties"]["priority"]["enum"] == [
        "low",
        "medium",
        "high",
        "urgent",
    ]
    assert spec.input_schema["additionalProperties"] is False
    assert "user_id" not in spec.input_schema["properties"]


# --- validation -----------------------------------------------------------


async def test_a_tool_outside_the_allowlist_is_blocked(make_executor) -> None:
    """Enforced in the executor, not in the prompt (D2)."""
    executor, _, _ = await make_executor()
    result = await executor.execute(
        ToolProposal(
            tool="create_task",
            arguments={"title": "Sneak this in"},
            idempotency_key="k1",
            agent="knowledge",
        )
    )
    assert result.ok is False
    assert result.failure is ValidationFailure.NOT_ALLOWED
    assert "knowledge" in (result.error or "")


async def test_an_unknown_tool_is_blocked(make_executor) -> None:
    executor, _, _ = await make_executor()
    result = await executor.execute(ToolProposal(tool="drop_database", arguments={}, agent="task"))
    assert result.failure is ValidationFailure.UNKNOWN_TOOL


async def test_a_proposal_may_not_set_user_id(make_executor) -> None:
    """Section 8: ownership comes from the token, never from model output."""
    executor, _, _ = await make_executor()
    result = await executor.execute(
        ToolProposal(
            tool="create_task",
            arguments={"title": "Act as someone else", "user_id": str(uuid.uuid4())},
            idempotency_key="k1",
            agent="task",
        )
    )
    assert result.failure is ValidationFailure.IDENTITY_FIELD


async def test_unknown_fields_are_rejected_not_dropped(make_executor) -> None:
    executor, _, _ = await make_executor()
    result = await executor.execute(
        ToolProposal(
            tool="create_task",
            arguments={"title": "Fine", "force": True},
            idempotency_key="k1",
            agent="task",
        )
    )
    assert result.failure is ValidationFailure.SCHEMA_INVALID
    assert "force" in (result.error or "")


@pytest.mark.parametrize(
    ("arguments", "fragment"),
    [
        ({}, "title"),
        ({"title": ""}, "title"),
        ({"title": "x", "priority": "catastrophic"}, "priority"),
        ({"title": "x", "due_at": "next friday"}, "due_at"),
    ],
)
async def test_bad_arguments_are_rejected(make_executor, arguments, fragment) -> None:
    executor, _, _ = await make_executor()
    result = await executor.execute(
        ToolProposal(tool="create_task", arguments=arguments, idempotency_key="k1", agent="task")
    )
    assert result.failure is ValidationFailure.SCHEMA_INVALID
    assert fragment in (result.error or "")


async def test_a_state_change_without_an_idempotency_key_is_blocked(make_executor) -> None:
    executor, _, _ = await make_executor()
    result = await executor.execute(
        ToolProposal(tool="create_task", arguments={"title": "No key"}, agent="task")
    )
    assert result.failure is ValidationFailure.MISSING_IDEMPOTENCY_KEY


async def test_an_unimplemented_tool_names_its_phase(make_executor) -> None:
    executor, _, _ = await make_executor()
    result = await executor.execute(
        ToolProposal(tool="task_stats", arguments={"metric": "overdue_count"}, agent="analysis")
    )
    assert result.failure is ValidationFailure.NOT_IMPLEMENTED


def test_every_state_changing_tool_is_declared_as_such() -> None:
    assert {ToolName.CREATE_TASK, ToolName.UPDATE_TASK, ToolName.SET_REMINDER} == STATE_CHANGING
    assert ToolName.LIST_TASKS not in STATE_CHANGING
    assert ToolName.SEARCH_DOCUMENTS not in STATE_CHANGING


# --- execution, idempotency and audit -------------------------------------


async def test_a_valid_proposal_executes_and_is_audited(make_executor) -> None:
    executor, user_id, session = await make_executor()
    result = await executor.execute(
        ToolProposal(
            tool="create_task",
            arguments={"title": "Review the lease", "priority": "high"},
            idempotency_key="req-1:create_task:0",
            agent="task",
        )
    )
    assert result.ok is True
    assert result.output["title"] == "Review the lease"
    assert result.output["priority"] == "high"

    audited = await AuditRepository(session).by_idempotency_key(user_id, "req-1:create_task:0")
    assert audited is not None
    assert audited.validation_ok is True
    assert audited.executed_args["title"] == "Review the lease"
    assert audited.agent == "task"


async def test_a_retry_with_the_same_key_does_not_duplicate(make_executor) -> None:
    """Section 8: 'a retry cannot create duplicates'."""
    executor, user_id, session = await make_executor()
    proposal = ToolProposal(
        tool="create_task",
        arguments={"title": "Only once"},
        idempotency_key="req-2:create_task:0",
        agent="task",
    )
    first = await executor.execute(proposal)
    second = await executor.execute(proposal)

    assert first.ok and second.ok
    assert second.idempotent_replay is True
    assert first.output["task_id"] == second.output["task_id"]

    count = (
        await session.execute(
            sa.text("SELECT count(*) FROM tasks WHERE user_id = :u AND title = 'Only once'"),
            {"u": user_id},
        )
    ).scalar_one()
    assert count == 1


async def test_a_rejected_proposal_is_audited_too(make_executor) -> None:
    """A validator blocking a bad call is a measurable result, not a non-event."""
    executor, user_id, session = await make_executor()
    await executor.execute(
        ToolProposal(tool="create_task", arguments={}, idempotency_key="k", agent="task")
    )
    rows = await AuditRepository(session).for_request(user_id, executor.request_id)
    assert len(rows) == 1
    assert rows[0].validation_ok is False
    assert "schema_invalid" in rows[0].validation_error


async def test_a_rejected_proposal_does_not_burn_its_key(make_executor) -> None:
    """A corrected retry must still be able to use the same key."""
    executor, _, _ = await make_executor()
    key = "req-3:create_task:0"
    bad = await executor.execute(
        ToolProposal(tool="create_task", arguments={"title": ""}, idempotency_key=key, agent="task")
    )
    good = await executor.execute(
        ToolProposal(
            tool="create_task", arguments={"title": "Corrected"}, idempotency_key=key, agent="task"
        )
    )
    assert bad.ok is False
    assert good.ok is True
    assert good.idempotent_replay is False


async def test_one_user_cannot_read_another_users_documents(make_executor) -> None:
    """Section 15: per-user isolation, enforced at the repository layer."""
    executor_a, user_a, session_a = await make_executor()
    executor_b, _, _ = await make_executor()

    from app.db.models import Chunk, Document

    document = Document(
        user_id=user_a,
        filename="private.md",
        suffix=".md",
        byte_size=10,
        sha256=uuid.uuid4().hex,
        stored_path="/tmp/x",
        status="ready",
    )
    session_a.add(document)
    await session_a.flush()
    session_a.add(
        Chunk(
            document_id=document.id,
            user_id=user_a,
            ordinal=0,
            text="The secret compliance deadline is the 14th.",
            embedding=await HashingEmbedder(384).embed_one(
                "The secret compliance deadline is the 14th."
            ),
        )
    )
    await session_a.commit()

    mine = await executor_a.execute(
        ToolProposal(
            tool="search_documents", arguments={"query": "compliance deadline"}, agent="knowledge"
        )
    )
    theirs = await executor_b.execute(
        ToolProposal(
            tool="search_documents", arguments={"query": "compliance deadline"}, agent="knowledge"
        )
    )
    assert mine.output["chunks"], "the owner should find their own chunk"
    assert theirs.output["chunks"] == [], "another user must see nothing"
