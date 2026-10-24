"""The Phase 1 gate, end to end.

Upload a document, ask a question about it, create a task from it, and
reconstruct the whole run from its trace -- against ``FakeLLM``, so this runs
in CI with no credentials.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from httpx import AsyncClient

from app.agents.contracts import KnowledgeResult, TaskPlan, TaskProposal
from app.core.llm.fake import FakeLLM
from app.graph.build import STAGES
from app.nlp.analyzer import LLMIntent
from tests.conftest import route_to

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _drafting_calls(llm) -> list:
    """Calls that asked the model to write an answer from passages."""
    return [c for c in llm.calls if "<passages>" in "".join(m.content for m in c.messages)]


pytestmark = pytest.mark.needs_db

LEASE = """# Commercial Lease Agreement

1. TERM

The term of this lease begins on 1 March 2026 and continues for 24 months.

2. RENT

Rent of 45,000 is payable monthly in advance on the first day of each month.

3. REPORTING

The tenant must deliver a compliance report to the landlord. The compliance
report is due on the 14th of each quarter.
"""


async def _upload(client: AsyncClient, auth: dict[str, str], name: str, body: str) -> dict:
    response = await client.post(
        "/documents", headers=auth, files={"file": (name, body.encode(), "text/markdown")}
    )
    assert response.status_code == 201, response.text
    return response.json()


async def test_document_is_ingested_and_chunked(
    app_client: AsyncClient, auth: dict[str, str]
) -> None:
    uploaded = await _upload(app_client, auth, "lease.md", LEASE)
    assert uploaded["chunks"] >= 1
    assert uploaded["document"]["status"] == "ready"
    assert uploaded["document"]["page_count"] == 1

    listed = await app_client.get("/documents", headers=auth)
    assert [d["filename"] for d in listed.json()] == ["lease.md"]


async def test_the_same_file_twice_is_refused(
    app_client: AsyncClient, auth: dict[str, str]
) -> None:
    await _upload(app_client, auth, "lease.md", LEASE)
    again = await app_client.post(
        "/documents", headers=auth, files={"file": ("lease.md", LEASE.encode(), "text/markdown")}
    )
    assert again.status_code == 400
    assert "Already uploaded" in again.json()["detail"]


async def test_a_real_pdf_is_ingested_with_its_pages(
    app_client: AsyncClient, auth: dict[str, str]
) -> None:
    """Page numbers come from the file, because a citation the user cannot
    locate in the source is not a citation."""
    pdf = (FIXTURES / "vendor_contract.pdf").read_bytes()
    response = await app_client.post(
        "/documents", headers=auth, files={"file": ("contract.pdf", pdf, "application/pdf")}
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["document"]["status"] == "ready"
    assert body["document"]["page_count"] == 2
    assert body["chunks"] >= 2


async def test_a_real_docx_is_ingested(app_client: AsyncClient, auth: dict[str, str]) -> None:
    docx = (FIXTURES / "service_agreement.docx").read_bytes()
    response = await app_client.post(
        "/documents",
        headers=auth,
        files={
            "file": (
                "agreement.docx",
                docx,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert response.status_code == 201, response.text
    assert response.json()["document"]["status"] == "ready"
    assert response.json()["chunks"] >= 1


async def test_a_corrupt_pdf_is_rejected_with_a_readable_reason(
    app_client: AsyncClient, auth: dict[str, str]
) -> None:
    response = await app_client.post(
        "/documents",
        headers=auth,
        files={"file": ("broken.pdf", b"%PDF-1.4 not really a pdf", "application/pdf")},
    )
    assert response.status_code == 415
    assert "PDF" in response.json()["detail"]


async def test_answers_a_document_question_with_citations(
    app_client: AsyncClient, auth: dict[str, str], fake_llm: FakeLLM
) -> None:
    await _upload(app_client, auth, "lease.md", LEASE)
    fake_llm.script(
        LLMIntent(intent="extract_information"),
        route_to("knowledge"),
        KnowledgeResult(
            answer_draft="The compliance report is due on the 14th of each quarter [1].",
            evidence_sufficient=True,
        ),
    )

    response = await app_client.post(
        "/chat", headers=auth, json={"message": "When is the compliance report due?"}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert "14th" in body["response"]
    assert body["declined"] is False
    assert body["citations"], "an answer from documents must carry citations"
    assert body["citations"][0]["document_name"] == "lease.md"
    assert body["trace_url"] == f"/traces/{body['request_id']}"


async def test_creates_a_task_and_links_it_to_its_evidence(
    app_client: AsyncClient, auth: dict[str, str], fake_llm: FakeLLM
) -> None:
    await _upload(app_client, auth, "lease.md", LEASE)
    fake_llm.script(
        LLMIntent(intent="create_task"),
        route_to("knowledge", "task"),
        KnowledgeResult(
            answer_draft="The compliance report is due on the 14th [1].",
            evidence_sufficient=True,
        ),
        TaskPlan(
            proposals=[TaskProposal(tool="create_task", title="Deliver the compliance report")],
            message="Added a task to deliver the compliance report.",
        ),
    )

    response = await app_client.post(
        "/chat",
        headers=auth,
        json={"message": "Create a task to deliver the compliance report."},
    )
    assert response.status_code == 200, response.text
    assert "Deliver the compliance report" in response.json()["response"]

    tasks = (await app_client.get("/tasks", headers=auth)).json()
    assert len(tasks) == 1
    assert tasks[0]["title"] == "Deliver the compliance report"
    # Provenance: the task points back at the chunk it came from.
    assert tasks[0]["source_document_id"] is not None
    assert tasks[0]["source_chunk_id"] is not None


async def test_declines_when_there_is_no_evidence(
    app_client: AsyncClient, auth: dict[str, str], fake_llm: FakeLLM
) -> None:
    """Section 7's hallucination control: no documents, no answer."""
    fake_llm.script(LLMIntent(intent="ask_document_question"), route_to("knowledge"))
    response = await app_client.post(
        "/chat", headers=auth, json={"message": "What is the capital of France?"}
    )
    body = response.json()
    assert body["declined"] is True
    assert "could not find support" in body["response"]
    assert body["citations"] == []
    # The model was never asked to draft an answer it had no evidence for.
    # Other calls (intent, memory extraction) are expected; what must not
    # appear is a drafting call carrying passages.
    assert not _drafting_calls(fake_llm)


async def test_threshold_declines_even_when_documents_exist(
    app_client: AsyncClient, auth: dict[str, str], fake_llm: FakeLLM, settings
) -> None:
    """The decline is driven by the threshold, not by an empty corpus.

    With the document present but the bar raised out of reach, the system must
    still refuse to answer -- that is the control being measured, and the
    previous test (no documents at all) cannot distinguish the two.
    """
    await _upload(app_client, auth, "lease.md", LEASE)
    settings.rag.sufficiency_min_similarity = 0.999
    fake_llm.script(LLMIntent(intent="extract_information"), route_to("knowledge"))
    body = (
        await app_client.post(
            "/chat", headers=auth, json={"message": "When is the compliance report due?"}
        )
    ).json()
    assert body["declined"] is True
    assert "below the" in body["response"] and "threshold" in body["response"]
    assert not _drafting_calls(fake_llm), (
        "the model must not be asked to draft an unsupported answer"
    )


async def test_threshold_ablation_answers_anyway(
    app_client: AsyncClient, auth: dict[str, str], fake_llm: FakeLLM, settings
) -> None:
    """Ablation 5: with the threshold off the system answers regardless, which
    is what makes the threshold's contribution measurable."""
    await _upload(app_client, auth, "lease.md", LEASE)
    settings.rag.sufficiency_min_similarity = 0.999
    settings.ablation.retrieval_threshold = False
    fake_llm.script(
        LLMIntent(intent="extract_information"),
        route_to("knowledge"),
        KnowledgeResult(answer_draft="Due on the 14th [1].", evidence_sufficient=True),
    )
    body = (
        await app_client.post(
            "/chat", headers=auth, json={"message": "When is the compliance report due?"}
        )
    ).json()
    assert body["declined"] is False
    assert "14th" in body["response"]


async def test_trace_reconstructs_the_whole_run(
    app_client: AsyncClient, auth: dict[str, str], fake_llm: FakeLLM
) -> None:
    await _upload(app_client, auth, "lease.md", LEASE)
    fake_llm.script(
        LLMIntent(intent="create_task"),
        route_to("knowledge", "task"),
        KnowledgeResult(answer_draft="Due on the 14th [1].", evidence_sufficient=True),
        TaskPlan(
            proposals=[TaskProposal(tool="create_task", title="Deliver the compliance report")],
            message="Added a task to deliver the compliance report.",
        ),
    )
    chat = (
        await app_client.post(
            "/chat", headers=auth, json={"message": "Add a task for the compliance report."}
        )
    ).json()

    trace = await app_client.get(f"/traces/{chat['request_id']}", headers=auth)
    assert trace.status_code == 200, trace.text
    body = trace.json()

    # Every lifecycle stage reported, in order.
    stages = [e["stage"] for e in body["events"]]
    assert set(stages) >= set(STAGES) - {"clarify"} or "clarify" in stages
    assert stages.index("nlp") < stages.index("route") < stages.index("respond")

    # Stubs are labelled as stubs, so nothing reads as more built than it is.
    by_stage = {e["stage"]: e for e in body["events"]}
    assert by_stage["route"]["status"] == "ok"
    assert by_stage["route"]["agent"] == "supervisor"
    # Phase 8: verification runs for real. "not_run" would mean the ablation
    # switched it off, which this request did not.
    assert by_stage["verify"]["status"] in {"ok", "fail", "retry"}
    assert by_stage["respond"]["status"] == "ok"

    # Both tool calls are in the audit log with their proposals.
    tools = {t["tool"] for t in body["tool_calls"]}
    assert tools == {"search_documents", "create_task"}
    create = next(t for t in body["tool_calls"] if t["tool"] == "create_task")
    assert create["validation_ok"] is True
    assert create["agent"] == "task"
    # The tagger found no TASK_TITLE span here, so the title falls back to
    # the resolved query with its task-creation framing stripped.
    assert create["result"]["title"] == "Deliver the compliance report"

    # The configuration that produced this response is recorded with it.
    assert body["config_snapshot"]["routes"]["knowledge"] == "fake:fake-1"
    # The snapshot records exactly what was non-default about this run: tests
    # drive intent from FakeLLM so they need no trained artifact.
    assert body["config_snapshot"]["ablation_diff"] == {"nlp_intent_variant": "llm"}
    assert body["config_snapshot"]["nlp_source"] == "llm"
    assert body["total_latency_ms"] >= 0


async def test_follow_up_turn_resolves_a_pronoun_from_the_previous_turn(
    app_client: AsyncClient, auth: dict[str, str], fake_llm: FakeLLM
) -> None:
    """The point of assembling context before NLP: "it" must find an
    antecedent in the previous turn and reach retrieval as a standalone query."""
    await _upload(app_client, auth, "lease.md", LEASE)
    fake_llm.script(
        LLMIntent(intent="ask_document_question"),
        route_to("knowledge"),
        "Rent is 45,000 monthly [1].",
        LLMIntent(intent="ask_document_question"),
        route_to("knowledge"),
        KnowledgeResult(
            answer_draft="On the first day of each month [1].", evidence_sufficient=True
        ),
    )
    first = (
        await app_client.post(
            "/chat", headers=auth, json={"message": "What is the rent in the lease?"}
        )
    ).json()
    second = (
        await app_client.post(
            "/chat",
            headers=auth,
            json={"message": "And when is it payable?", "session_id": first["session_id"]},
        )
    ).json()

    # The resolved query reaches the trace, and it no longer contains a bare
    # pronoun: reference resolution found "the rent" in turn one.
    trace = (await app_client.get(f"/traces/{second['request_id']}", headers=auth)).json()
    nlp = next(e for e in trace["events"] if e["stage"] == "nlp")
    resolved = nlp["detail"]["standalone_query"]
    assert resolved != "And when is it payable?", "the pronoun was not resolved"
    # "it" resolved to the antecedent the tagger actually tracked in turn one.
    assert "lease" in resolved.lower()
    assert "it" not in resolved.lower().split()
    assert nlp["detail"]["references_resolved"]


async def test_ambiguity_gate_asks_instead_of_acting(
    app_client: AsyncClient, auth: dict[str, str], fake_llm: FakeLLM, settings
) -> None:
    """The short-circuit: when a request is too ambiguous, no agent runs, no
    tool is proposed, and nothing is written."""
    settings.nlp.ambiguity_threshold = 0.5
    fake_llm.script(LLMIntent(intent="create_task"), route_to("task"))

    body = (await app_client.post("/chat", headers=auth, json={"message": "Add a task."})).json()

    assert body["clarification_question"], "an ambiguous request must produce a question"
    assert body["response"] == body["clarification_question"]
    assert (await app_client.get("/tasks", headers=auth)).json() == []

    trace = (await app_client.get(f"/traces/{body['request_id']}", headers=auth)).json()
    stages = [e["stage"] for e in trace["events"]]
    assert "clarify" in stages
    # Short-circuited: the agent and tool stages never ran.
    assert "agents" not in stages
    assert trace["tool_calls"] == []


async def test_a_complete_request_does_not_trigger_the_gate(
    app_client: AsyncClient, auth: dict[str, str], fake_llm: FakeLLM, settings
) -> None:
    settings.nlp.ambiguity_threshold = 0.5
    await _upload(app_client, auth, "lease.md", LEASE)
    fake_llm.script(
        LLMIntent(intent="ask_document_question"),
        route_to("knowledge"),
        KnowledgeResult(
            answer_draft="The compliance report is due on the 14th [1].", evidence_sufficient=True
        ),
    )
    body = (
        await app_client.post(
            "/chat", headers=auth, json={"message": "When is the compliance report due?"}
        )
    ).json()
    assert body["clarification_question"] is None
    assert "14th" in body["response"]


async def test_the_trace_reports_whether_the_response_was_verified(
    app_client: AsyncClient, auth: dict[str, str], fake_llm: FakeLLM
) -> None:
    """The schema promised a verification report the endpoint never filled, so
    the trace view could not show whether a response had been checked."""
    await _upload(app_client, auth, "lease.md", LEASE)
    fake_llm.script(
        LLMIntent(intent="ask_document_question"),
        route_to("knowledge"),
        KnowledgeResult(answer_draft="Due on the 14th [1].", evidence_sufficient=True),
    )
    chat = await app_client.post(
        "/chat", headers=auth, json={"message": "When is the compliance report due?"}
    )
    assert chat.status_code == 200, chat.text
    request_id = chat.json()["request_id"]

    trace = await app_client.get(f"/traces/{request_id}", headers=auth)
    assert trace.status_code == 200, trace.text
    report = trace.json()["verification_report"]
    assert report is not None, "the trace must say whether verification ran"
    # "not_run" is not a pass, and the four-valued status survives the trip.
    assert report["status"] in {"pass", "fail", "retry", "not_run"}
    assert isinstance(report["action_checks"], list)
    assert report["detail"]
