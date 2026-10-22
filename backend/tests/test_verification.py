"""Phase 8: verification and recovery.

The injected-failure set is the point of this file. A checker that has never
been shown a failure has not been tested; each case below plants a specific
defect and asserts the checker names it.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

import pytest

from app.agents.contracts import Citation, VerificationReport
from app.verification.checks import (
    check_citations,
    check_claims,
    content_words,
    read_back_actions,
    split_claims,
)

# --- doubles ---------------------------------------------------------------


@dataclass
class FakeRow:
    id: uuid.UUID
    title: str = "Deliver the compliance report"
    status: str = "open"
    priority: str = "medium"
    notes: str | None = None


class FakeTasks:
    def __init__(self, rows: dict[uuid.UUID, FakeRow] | None = None) -> None:
        self.rows = rows or {}

    async def get(self, user_id: uuid.UUID, task_id: uuid.UUID) -> FakeRow | None:  # noqa: ARG002
        return self.rows.get(task_id)


class FakeReminders:
    def __init__(self, rows: list[Any] | None = None) -> None:
        self.rows = rows or []

    async def for_task(self, user_id: uuid.UUID, task_id: uuid.UUID) -> list[Any]:  # noqa: ARG002
        return self.rows


@dataclass
class FakeResult:
    tool: str
    ok: bool
    output: dict[str, Any] | None
    failure: Any = None


def _passage(text: str, chunk_id: uuid.UUID | None = None) -> dict[str, Any]:
    return {"chunk_id": str(chunk_id or uuid.uuid4()), "text": text}


# --- action read-back ------------------------------------------------------


async def test_a_matching_row_passes_read_back() -> None:
    task_id = uuid.uuid4()
    tasks = FakeTasks({task_id: FakeRow(task_id)})
    checks = await read_back_actions(
        [
            FakeResult(
                "create_task",
                True,
                {
                    "task_id": str(task_id),
                    "title": "Deliver the compliance report",
                    "status": "open",
                    "priority": "medium",
                },
            )
        ],
        tasks=tasks,
        reminders=FakeReminders(),
        user_id=uuid.uuid4(),
    )
    assert len(checks) == 1
    assert checks[0].ok is True


async def test_a_row_that_was_never_written_is_caught() -> None:
    """Injected failure: the executor claimed success; the row is absent."""
    checks = await read_back_actions(
        [FakeResult("create_task", True, {"task_id": str(uuid.uuid4()), "title": "Ghost"})],
        tasks=FakeTasks({}),
        reminders=FakeReminders(),
        user_id=uuid.uuid4(),
    )
    assert checks[0].ok is False
    assert "no such row" in checks[0].detail


async def test_a_field_that_does_not_match_is_named() -> None:
    """Injected failure: the stored title differs from the claimed one."""
    task_id = uuid.uuid4()
    tasks = FakeTasks({task_id: FakeRow(task_id, title="Something else")})
    checks = await read_back_actions(
        [FakeResult("create_task", True, {"task_id": str(task_id), "title": "Claimed title"})],
        tasks=tasks,
        reminders=FakeReminders(),
        user_id=uuid.uuid4(),
    )
    assert checks[0].ok is False
    assert "title" in checks[0].detail
    assert VerificationReport.MISMATCH in checks[0].render()


async def test_a_reminder_not_attached_to_its_task_is_caught() -> None:
    """Injected failure: set_reminder reported an id that is not on the task."""
    checks = await read_back_actions(
        [
            FakeResult(
                "set_reminder",
                True,
                {"reminder_id": str(uuid.uuid4()), "task_id": str(uuid.uuid4())},
            )
        ],
        tasks=FakeTasks(),
        reminders=FakeReminders([]),
        user_id=uuid.uuid4(),
    )
    assert checks[0].ok is False


async def test_a_failed_tool_result_is_not_read_back() -> None:
    """Nothing was claimed, so there is nothing to verify."""
    checks = await read_back_actions(
        [FakeResult("create_task", False, None)],
        tasks=FakeTasks(),
        reminders=FakeReminders(),
        user_id=uuid.uuid4(),
    )
    assert checks == []


# --- citation validity -----------------------------------------------------


def test_a_citation_to_a_retrieved_chunk_is_valid() -> None:
    chunk_id = uuid.uuid4()
    ok, problems = check_citations(
        [Citation(chunk_id=chunk_id, document_id=uuid.uuid4(), document_name="a.md")],
        {str(chunk_id)},
    )
    assert ok is True
    assert problems == []


def test_a_citation_to_something_never_retrieved_is_caught() -> None:
    """Injected failure: a fabricated citation."""
    ok, problems = check_citations(
        [Citation(chunk_id=uuid.uuid4(), document_id=uuid.uuid4(), document_name="a.md")],
        {str(uuid.uuid4())},
    )
    assert ok is False
    assert "was not retrieved" in problems[0]


# --- claim support ---------------------------------------------------------


def test_a_claim_drawn_from_a_passage_is_supported() -> None:
    passage = _passage("The compliance report is due on the 14th of each quarter.")
    verdicts = check_claims("The compliance report is due on the 14th of each quarter.", [passage])
    assert len(verdicts) == 1
    assert verdicts[0].supported is True
    assert verdicts[0].supporting_chunk_ids


def test_an_invented_claim_is_caught() -> None:
    """Injected failure: a sentence with no basis in the retrieved text."""
    passage = _passage("The compliance report is due on the 14th of each quarter.")
    verdicts = check_claims("Kubernetes autoscaling requires a metrics server.", [passage])
    assert verdicts[0].supported is False
    assert "shares enough content" in (verdicts[0].note or "")


def test_only_the_invented_sentence_of_a_mixed_answer_is_flagged() -> None:
    passage = _passage("Rent is 45,000, payable monthly in advance.")
    verdicts = check_claims(
        "Rent is 45,000, payable monthly in advance. The landlord also provides parking.",
        [passage],
    )
    assert [v.supported for v in verdicts] == [True, False]


def test_claim_support_does_not_claim_to_catch_contradiction() -> None:
    """The documented limit of a lexical checker, pinned so it cannot be
    quietly overstated: a negated sentence shares the passage's words."""
    passage = _passage("The compliance report is due on the 14th of each quarter.")
    verdicts = check_claims("The compliance report is not due on the 14th.", [passage])
    assert verdicts[0].supported is True


def test_no_passages_means_no_verdicts_rather_than_a_silent_pass() -> None:
    assert check_claims("Anything at all.", []) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [("The report is due.", {"report", "due"}), ("A an the of", set())],
)
def test_content_words_drop_words_that_prove_nothing(text: str, expected: set[str]) -> None:
    assert content_words(text) == expected


def test_claims_split_on_sentence_boundaries() -> None:
    claims = split_claims("Rent is 45,000 monthly. Notice is three months. Ok.")
    assert len(claims) == 2  # "Ok." is too short to be a checkable claim


# --- the report's own rule -------------------------------------------------


def test_a_report_with_a_mismatch_is_not_actions_verified() -> None:
    report = VerificationReport(
        status="fail", action_checks=[f"create_task x: {VerificationReport.MISMATCH} -- gone"]
    )
    assert report.actions_verified is False


def test_a_report_with_nothing_to_check_counts_as_verified() -> None:
    assert VerificationReport(status="pass").actions_verified is True


# --- the hard rule: no success without a passing verification --------------


async def _respond(state) -> str:
    from app.graph.nodes.respond import make_respond

    node = make_respond(None)  # respond ignores deps
    result = await node(state)
    return result["final_response"]


def _state_with_created_task(report: VerificationReport | None):
    from app.graph.state import AgentState
    from app.tools.schemas import ToolResult

    return AgentState(
        request_id="req-verify",
        user_id=uuid.uuid4(),
        session_id=uuid.uuid4(),
        raw_input="Add a task to deliver the compliance report.",
        tool_results=[
            ToolResult(
                tool="create_task",
                agent="task",
                ok=True,
                output={"task_id": str(uuid.uuid4()), "title": "Deliver the compliance report"},
            )
        ],
        task_message="Added a task to deliver the compliance report.",
        verification_report=report,
    )


async def test_a_verified_action_is_reported_as_done() -> None:
    response = await _respond(
        _state_with_created_task(
            VerificationReport(status="pass", action_checks=["create_task x: ok -- matches"])
        )
    )
    assert "Deliver the compliance report" in response
    assert "could not confirm" not in response


async def test_an_unverified_action_is_never_reported_as_done() -> None:
    """The Phase 8 gate. The executor said it worked; the row says otherwise."""
    response = await _respond(
        _state_with_created_task(
            VerificationReport(
                status="fail",
                action_checks=[f"create_task x: {VerificationReport.MISMATCH} -- no such row"],
                detail="a claimed state change does not match the stored row",
            )
        )
    )
    assert "could not confirm" in response
    assert "Added a task" not in response


async def test_an_unsupported_answer_is_withheld() -> None:
    from app.agents.contracts import KnowledgeResult
    from app.graph.state import AgentState

    state = AgentState(
        request_id="req-verify",
        user_id=uuid.uuid4(),
        session_id=uuid.uuid4(),
        raw_input="When is the compliance report due?",
        knowledge_result=KnowledgeResult(
            answer_draft="Kubernetes autoscaling requires a metrics server.",
            evidence_sufficient=True,
        ),
        verification_report=VerificationReport(
            status="fail",
            grounded=False,
            detail="unsupported: Kubernetes autoscaling requires a metrics server.",
        ),
    )
    response = await _respond(state)
    assert "could not verify it against the passages" in response
    assert "Kubernetes" not in response.split("(")[0]


async def test_a_grounded_answer_survives_a_passing_report() -> None:
    from app.agents.contracts import KnowledgeResult
    from app.graph.state import AgentState

    state = AgentState(
        request_id="req-verify",
        user_id=uuid.uuid4(),
        session_id=uuid.uuid4(),
        raw_input="When is the compliance report due?",
        knowledge_result=KnowledgeResult(
            answer_draft="The compliance report is due on the 14th of each quarter.",
            evidence_sufficient=True,
        ),
        verification_report=VerificationReport(status="pass", grounded=True),
    )
    response = await _respond(state)
    assert "14th" in response
