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

import time
from typing import Any

from app.agents.contracts import Citation
from app.graph.deps import GraphDeps
from app.graph.nodes.agents import reminder_offset, wants_reminder
from app.graph.state import AgentState, NodeFn, TraceEvent


def _nothing_ran(state: AgentState) -> str:
    """What to say when no agent produced anything.

    "I was not able to produce an answer" is true but useless: it tells the
    user nothing about why, and leaves them with no next move. When the
    Supervisor decided the request needed no agent, say that and give its
    reason -- a routing decision the user can see is one they can argue with.
    """
    plan = state.routing_plan
    if plan is not None and not plan.steps:
        reason = (plan.rationale or "").strip()
        return (
            "I did not route that to any of my agents, so I have no answer for "
            "you. "
            + (f"The reason given was: {reason}" if reason else "No reason was given.")
            + " If it was about one of your documents, try naming the document."
        )
    return (
        "I was not able to produce an answer for that. The trace for this "
        "request shows which stage stopped."
    )


STATE_CHANGING_TOOLS = ("create_task", "update_task", "set_reminder")


def is_declined(state: AgentState) -> bool:
    """Whether this turn is a decline, as the user should see it.

    A knowledge step that found no support is a decline only when nothing else
    was achieved. When it was a lookup in front of a task (DECISIONS #104) and
    the task was created, the turn did what was asked: reporting it as
    "declined -- no evidence" beside "Added a task" contradicted itself
    (DECISIONS #105).
    """
    knowledge = state.knowledge_result
    if not (knowledge and not knowledge.evidence_sufficient):
        return False
    return not any(r.ok and r.output for r in state.tool_results if r.tool in STATE_CHANGING_TOOLS)


def make_respond(deps: GraphDeps) -> NodeFn:  # noqa: ARG001
    async def respond(state: AgentState) -> dict[str, Any]:
        if state.clarification_question:
            return {
                "final_response": state.clarification_question,
                "trace": [
                    TraceEvent(stage="respond", status="ok", summary="asked a clarifying question")
                ],
            }

        analysis = state.analysis_result
        knowledge = state.knowledge_result
        report = state.verification_report
        # Section 9's hard rule: a success is only ever reported on the back of
        # a verification that passed. A report that was never produced
        # (``not_run``) is not a pass, but it is also not a failure -- it is
        # the ablation's doing, and the harness records which ran.
        verification_rejected = report is not None and report.status == "fail"
        actions_verified = report is None or report.actions_verified
        grounding_rejected = verification_rejected and report is not None and not report.grounded
        answer: str | None = None
        # Citations belong to an answer, not to a decline. Attaching them to
        # "I could not find support" produced a response that cited sources
        # for a claim it had just refused to make.
        answered_from_evidence = (
            bool(knowledge and knowledge.evidence_sufficient and knowledge.answer_draft)
            and not grounding_rejected
        )
        if answered_from_evidence and knowledge is not None:
            answer = knowledge.answer_draft
        elif grounding_rejected and knowledge is not None:
            # The draft existed; verification found it unsupported by the
            # passages it cited. Withholding it is the point of the check.
            answer = (
                "I drafted an answer but could not verify it against the passages "
                "it cited, so I would rather not give it to you. "
                f"({report.detail if report else 'grounding check failed'})"
            )
        elif knowledge is not None and is_declined(state):
            answer = (
                "I could not find support for that in your uploaded documents, "
                "so I would rather not guess. "
                f"({knowledge.insufficiency_reason or 'the model did not produce an answer'})"
            )

        # Only tool results describe what happened. The Task agent's own
        # sentence is written before anything executes, so it is used only to
        # phrase a success -- never to assert one.
        action_lines: list[str] = []
        state_changes = [
            r
            for r in state.tool_results
            if r.tool in STATE_CHANGING_TOOLS
        ]
        succeeded = [r for r in state_changes if r.ok and r.output]
        for result in state_changes:
            if result.ok and result.output and not actions_verified:
                # The executor reported success; reading the row back did not
                # confirm it. Saying "done" here is the failure mode stage 8
                # exists to prevent.
                action_lines.append(
                    f"I attempted to {result.tool.replace('_', ' ')} but could not confirm "
                    "it was saved. Please check before relying on it."
                )
            elif result.ok and result.output:
                action_lines.append(_describe_action(result))
            else:
                action_lines.append(
                    f"I could not {result.tool.replace('_', ' ')}: "
                    f"{result.error or 'the proposal was rejected'}."
                )
        if succeeded and actions_verified and state.task_message and len(succeeded) > 1:
            # Several actions at once read better as one sentence.
            action_lines = [state.task_message]
        # DECISIONS #107: every requested subtask is accounted for. A task the
        # user asked to be reminded about, with no reminder set, is reported as
        # incomplete rather than left for the task message to imply.
        created_ok = any(r.tool == "create_task" for r in succeeded)
        reminded_ok = any(r.tool == "set_reminder" for r in succeeded)
        if wants_reminder(state.raw_input) and created_ok and not reminded_ok:
            reason = (
                "the task has no due date to count back from"
                if reminder_offset(state.raw_input)
                else "no reminder time could be determined"
            )
            action_lines = [
                line for line in action_lines if "reminder" not in line.lower()
            ] or action_lines
            action_lines.append(f"You also asked for a reminder, but none was set: {reason}.")

        # When the user asked for an action, the outcome of that action leads.
        # Trailing it after a paragraph of document prose buries the one thing
        # they asked for.
        findings = (
            "\n".join(f"- {f}" for f in analysis.findings)
            if analysis and analysis.findings
            else None
        )
        body = answer or findings
        parts = [*action_lines, body] if action_lines else [body]

        citations: list[Citation] = []
        if answered_from_evidence and knowledge:
            citations = list(knowledge.citations)
        elif findings and analysis:
            citations = list(analysis.citations)
        if citations:
            parts.append(f"Sources: {_render_sources(citations)}")

        response = "\n\n".join(p for p in parts if p) or _nothing_ran(state)
        return {
            "final_response": response,
            "citations": citations,
            "trace": [
                TraceEvent(
                    stage="respond",
                    status="ok",
                    summary=f"{len(response)} chars, {len(citations)} citation(s)",
                    detail={
                        "declined": is_declined(state),
                        "verification": report.status if report else "absent",
                        "withheld_for_grounding": grounding_rejected,
                        "withheld_for_read_back": not actions_verified,
                    },
                )
            ],
        }

    return respond


def _describe_action(result: Any) -> str:
    """What actually happened, from the executed result rather than the plan."""
    output = result.output or {}
    if result.tool == "create_task":
        return f'Added a task: "{output.get("title")}".'
    if result.tool == "update_task":
        return f'Updated "{output.get("title")}".'
    if result.tool == "set_reminder":
        return f"Set a reminder for {output.get('remind_at', 'that task')}."
    return f"Completed {result.tool.replace('_', ' ')}."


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
    """Stage 10: the memory write policy.

    An LLM proposes candidate memories; a deterministic filter decides which
    are stored. The filter is where the rules live, because a prompt is a
    request and a function is a guarantee -- a model asked nicely not to store
    a password will eventually store one.

    Every rejection is recorded with its reason, so the evaluation can report
    *why* candidates were dropped rather than only how many.
    """

    async def persist(state: AgentState) -> dict[str, Any]:
        if not deps.settings.ablation.long_term_memory:
            return {
                "trace": [
                    TraceEvent(
                        stage="persist",
                        status="skipped",
                        summary="long-term memory disabled (ablation)",
                    )
                ]
            }
        if deps.long_term is None or deps.memory_llm is None:
            return {
                "trace": [
                    TraceEvent(
                        stage="persist",
                        status="stub",
                        summary="trace written by the chat endpoint; no memory store",
                    )
                ]
            }

        from app.memory.write_policy import apply_policy, propose

        started = time.perf_counter()
        candidates = await propose(deps.memory_llm, state.raw_input, state.final_response)
        if not candidates:
            return {
                "trace": [
                    TraceEvent(
                        stage="persist",
                        status="ok",
                        summary="nothing durable to remember from this turn",
                        latency_ms=(time.perf_counter() - started) * 1000,
                    )
                ]
            }

        existing = await deps.long_term.existing_contents(deps.user_id)
        outcome = apply_policy(candidates, existing=existing, from_user_turn=True)
        written = await deps.long_term.write(
            deps.user_id,
            outcome.accepted,
            session_id=state.session_id,
        )
        return {
            "trace": [
                TraceEvent(
                    stage="persist",
                    status="ok",
                    summary=(
                        f"{len(candidates)} candidate(s) proposed, "
                        f"{len(written)} stored"
                        + (f", rejected: {outcome.rejections}" if outcome.rejections else "")
                    ),
                    latency_ms=(time.perf_counter() - started) * 1000,
                    detail={
                        "proposed": [c.model_dump() for c in candidates],
                        "stored": [c.content for c in outcome.accepted],
                        "rejections": outcome.rejections,
                        "decisions": [
                            {
                                "content": d.candidate.content,
                                "accepted": d.accepted,
                                "rejection": d.rejection.value if d.rejection else None,
                                "detail": d.detail,
                            }
                            for d in outcome.decisions
                        ],
                    },
                )
            ]
        }

    return persist
