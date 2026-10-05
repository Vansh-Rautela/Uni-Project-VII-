"""Stages 8-9: response generation and persistence.

**Built, with the honesty rules that the rest of the system depends on.**

* An answer is only produced when retrieval reported sufficient evidence;
  otherwise the system says it could not find support (Section 7).
* A success message about an action is only produced when a tool result says
  the action succeeded. "Never claim success without a passing verification
  report" becomes stricter in Phase 8; the weaker form holds here.
* Citations shown to the user carry document name and page.
"""

from __future__ import annotations

from typing import Any

from app.agents.contracts import Citation
from app.graph.deps import GraphDeps
from app.graph.state import AgentState, NodeFn, TraceEvent


def make_respond(deps: GraphDeps) -> NodeFn:  # noqa: ARG001
    async def respond(state: AgentState) -> dict[str, Any]:
        if state.clarification_question:
            return {
                "final_response": state.clarification_question,
                "trace": [
                    TraceEvent(stage="respond", status="ok", summary="asked a clarifying question")
                ],
            }

        knowledge = state.knowledge_result
        answer: str | None = None
        # Citations belong to an answer, not to a decline. Attaching them to
        # "I could not find support" produced a response that cited sources
        # for a claim it had just refused to make.
        answered_from_evidence = bool(
            knowledge and knowledge.evidence_sufficient and knowledge.answer_draft
        )
        if answered_from_evidence and knowledge is not None:
            answer = knowledge.answer_draft
        elif knowledge is not None:
            answer = (
                "I could not find support for that in your uploaded documents, "
                "so I would rather not guess. "
                f"({knowledge.insufficiency_reason or 'the model did not produce an answer'})"
            )

        action_lines: list[str] = []
        for result in (r for r in state.tool_results if r.tool == "create_task"):
            if result.ok and result.output:
                action_lines.append(f'Added a task: "{result.output.get("title")}".')
            else:
                action_lines.append(
                    f"I could not create the task: {result.error or 'the proposal was rejected'}."
                )

        # When the user asked for an action, the outcome of that action leads.
        # Trailing it after a paragraph of document prose buries the one thing
        # they asked for.
        parts = [*action_lines, answer] if action_lines else [answer]

        citations = list(knowledge.citations) if answered_from_evidence and knowledge else []
        if citations:
            parts.append(f"Sources: {_render_sources(citations)}")

        response = "\n\n".join(p for p in parts if p) or (
            "I was not able to produce an answer for that."
        )
        return {
            "final_response": response,
            "citations": citations,
            "trace": [
                TraceEvent(
                    stage="respond",
                    status="ok",
                    summary=f"{len(response)} chars, {len(citations)} citation(s)",
                    detail={"declined": bool(knowledge and not knowledge.evidence_sufficient)},
                )
            ],
        }

    return respond


def _render_sources(citations: list[Citation]) -> str:
    """One entry per distinct document and page.

    Several retrieved chunks routinely come from the same page; listing it
    three times is noise, not provenance. The chunk ids stay in the structured
    citations for the trace panel.
    """
    seen: dict[tuple[str, int | None], None] = {}
    for citation in citations:
        seen.setdefault((citation.document_name, citation.page_number), None)
    return ", ".join(
        f"[{i + 1}] {name}" + (f" p.{page}" if page else "") for i, (name, page) in enumerate(seen)
    )


def make_persist(deps: GraphDeps) -> NodeFn:
    async def persist(state: AgentState) -> dict[str, Any]:  # noqa: ARG001
        note = (
            "memory write policy arrives in phase 5"
            if deps.settings.ablation.long_term_memory
            else "long-term memory disabled (ablation)"
        )
        return {
            "trace": [
                TraceEvent(
                    stage="persist",
                    status="stub",
                    summary=f"trace is written by the chat endpoint; {note}",
                )
            ]
        }

    return persist
