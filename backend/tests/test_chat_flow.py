"""The Phase 1 gate, end to end.

Upload a document, ask a question about it, create a task from it, and
reconstruct the whole run from its trace -- against ``FakeLLM``, so this runs
in CI with no credentials.
"""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from app.agents.contracts import Phase1Analysis
from app.core.llm.fake import FakeLLM
from app.graph.build import STAGES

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


async def test_pdf_reports_the_phase_it_arrives_in(
    app_client: AsyncClient, auth: dict[str, str]
) -> None:
    response = await app_client.post(
        "/documents", headers=auth, files={"file": ("x.pdf", b"%PDF-1.4 fake", "application/pdf")}
    )
    assert response.status_code == 415
    assert "phase 4" in response.json()["detail"]


async def test_answers_a_document_question_with_citations(
    app_client: AsyncClient, auth: dict[str, str], fake_llm: FakeLLM
) -> None:
    await _upload(app_client, auth, "lease.md", LEASE)
    fake_llm.script(
        Phase1Analysis(
            intent="extract_information",
            standalone_query="When is the compliance report due in the lease?",
        ),
        "The compliance report is due on the 14th of each quarter [1].",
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
        Phase1Analysis(
            intent="create_task",
            standalone_query="Create a task to deliver the compliance report",
            task_title="Deliver the compliance report",
        ),
        "The compliance report is due on the 14th [1].",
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
    fake_llm.script(
        Phase1Analysis(
            intent="ask_document_question",
            standalone_query="What is the capital of France?",
        )
    )
    response = await app_client.post(
        "/chat", headers=auth, json={"message": "What is the capital of France?"}
    )
    body = response.json()
    assert body["declined"] is True
    assert "could not find support" in body["response"]
    assert body["citations"] == []
    # The model was never asked to draft an answer it had no evidence for.
    assert len(fake_llm.calls) == 1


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
    fake_llm.script(
        Phase1Analysis(intent="extract_information", standalone_query="compliance report deadline")
    )
    body = (
        await app_client.post(
            "/chat", headers=auth, json={"message": "When is the compliance report due?"}
        )
    ).json()
    assert body["declined"] is True
    assert "below the" in body["response"] and "threshold" in body["response"]
    assert len(fake_llm.calls) == 1, "the model must not be asked to draft an unsupported answer"


async def test_threshold_ablation_answers_anyway(
    app_client: AsyncClient, auth: dict[str, str], fake_llm: FakeLLM, settings
) -> None:
    """Ablation 5: with the threshold off the system answers regardless, which
    is what makes the threshold's contribution measurable."""
    await _upload(app_client, auth, "lease.md", LEASE)
    settings.rag.sufficiency_min_similarity = 0.999
    settings.ablation.retrieval_threshold = False
    fake_llm.script(
        Phase1Analysis(intent="extract_information", standalone_query="compliance report"),
        "Due on the 14th [1].",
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
        Phase1Analysis(
            intent="create_task",
            standalone_query="compliance report deadline",
            task_title="Deliver the compliance report",
        ),
        "Due on the 14th [1].",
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
    assert by_stage["route"]["status"] == "stub"
    assert by_stage["verify"]["status"] == "stub"
    assert by_stage["respond"]["status"] == "ok"

    # Both tool calls are in the audit log with their proposals.
    tools = {t["tool"] for t in body["tool_calls"]}
    assert tools == {"search_documents", "create_task"}
    create = next(t for t in body["tool_calls"] if t["tool"] == "create_task")
    assert create["validation_ok"] is True
    assert create["agent"] == "task"
    assert create["result"]["title"] == "Deliver the compliance report"

    # The configuration that produced this response is recorded with it.
    assert body["config_snapshot"]["routes"]["knowledge"] == "fake:fake-1"
    assert body["config_snapshot"]["ablation_diff"] == {}
    assert body["config_snapshot"]["nlp_source"] == "stub"
    assert body["total_latency_ms"] >= 0


async def test_follow_up_turn_sees_the_previous_one(
    app_client: AsyncClient, auth: dict[str, str], fake_llm: FakeLLM
) -> None:
    """Short-term memory is real from phase 1; it is what makes a follow-up work."""
    await _upload(app_client, auth, "lease.md", LEASE)
    fake_llm.script(
        Phase1Analysis(intent="ask_document_question", standalone_query="rent amount"),
        "Rent is 45,000 monthly [1].",
        Phase1Analysis(intent="ask_document_question", standalone_query="when is rent payable"),
        "On the first day of each month [1].",
    )
    first = (
        await app_client.post("/chat", headers=auth, json={"message": "How much is the rent?"})
    ).json()
    await app_client.post(
        "/chat",
        headers=auth,
        json={"message": "And when is it payable?", "session_id": first["session_id"]},
    )

    # The second turn's analysis call must have seen turn one -- which only
    # works because short-term context is assembled *before* NLP runs.
    second_turn_analysis = fake_llm.calls[2]
    history = "\n".join(m.content for m in second_turn_analysis.messages)
    assert "How much is the rent?" in history
    assert "Rent is 45,000 monthly" in history
    assert "And when is it payable?" in history
