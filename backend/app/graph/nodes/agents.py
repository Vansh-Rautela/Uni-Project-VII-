"""Stage 6: agent execution.

**Built in Phase 6.** The single inline path is gone. This node walks the
Supervisor's plan, hands each step to the agent that owns it, and carries
earlier results forward so a task step can link what it creates to the passage
a knowledge step found it in.

Two rules hold throughout:

* **Retrieval decides, not the agent.** The Knowledge agent is only asked to
  draft when the sufficiency decision has already said the evidence is there.
  An agent asked to answer without evidence answers anyway, which is the
  behaviour the sufficiency decision exists to prevent.
* **The agent proposes, the executor acts.** Every state change goes through
  the validator and the deterministic executor, which enforces the agent's
  allowlist regardless of what the agent asked for.
"""

from __future__ import annotations

from typing import Any

from app.agents.base import AgentContext
from app.agents.contracts import AnalysisResult, Citation, KnowledgeResult, TaskProposal
from app.graph.deps import GraphDeps
from app.graph.state import AgentState, NodeFn, TraceEvent
from app.tools.schemas import ToolName, ToolProposal

#: Agents that read documents before they do anything else.
RETRIEVING_AGENTS = ("knowledge", "analysis")


def _citations(chunks: list[dict[str, Any]]) -> list[Citation]:
    return [
        Citation(
            chunk_id=c["chunk_id"],
            document_id=c["document_id"],
            document_name=c["document_name"],
            page_number=c.get("page_number"),
            score=c.get("score", 0.0),
        )
        for c in chunks
    ]


def to_tool_proposal(
    proposal: TaskProposal, *, request_id: str, index: int, source: dict[str, Any] | None
) -> ToolProposal:
    """A typed task proposal becomes a tool proposal the executor can validate.

    The idempotency key is derived from the request and the step index, so a
    retry of the same step reuses it and cannot create a duplicate (Section 8).
    """
    arguments: dict[str, Any] = {}
    if proposal.tool == ToolName.CREATE_TASK.value:
        arguments = {"title": proposal.title or ""}
        if proposal.due_at:
            arguments["due_at"] = proposal.due_at
        if proposal.priority:
            arguments["priority"] = proposal.priority
        if proposal.notes:
            arguments["notes"] = proposal.notes
        if source:
            arguments["source_document_id"] = source["document_id"]
            arguments["source_chunk_id"] = source["chunk_id"]
    elif proposal.tool == ToolName.UPDATE_TASK.value:
        arguments = {"task_id": proposal.task_id or ""}
        for field in ("title", "status", "priority", "notes"):
            value = getattr(proposal, field, None)
            if value:
                arguments[field] = value
        if proposal.due_at:
            arguments["due_at"] = proposal.due_at
    elif proposal.tool == ToolName.SET_REMINDER.value:
        arguments = {"task_id": proposal.task_id or "", "remind_at": proposal.remind_at or ""}
    elif proposal.tool == ToolName.LIST_TASKS.value:
        arguments = {}
        if proposal.status:
            arguments["status"] = proposal.status

    state_changing = proposal.tool in {
        ToolName.CREATE_TASK.value,
        ToolName.UPDATE_TASK.value,
        ToolName.SET_REMINDER.value,
    }
    return ToolProposal(
        tool=proposal.tool,
        arguments=arguments,
        idempotency_key=f"{request_id}:{proposal.tool}:{index}" if state_changing else None,
        agent="task",
    )


def make_run_agents(deps: GraphDeps) -> NodeFn:
    async def run_agents(state: AgentState) -> dict[str, Any]:
        plan = state.routing_plan
        if plan is None or not plan.steps:
            return {
                "trace": [
                    TraceEvent(
                        stage="agents",
                        status="skipped",
                        summary=(
                            plan.rationale
                            if plan and plan.rationale
                            else "no agent step in the plan"
                        ),
                    )
                ]
            }
        if deps.team is None:
            return {
                "trace": [
                    TraceEvent(stage="agents", status="error", summary="no agents configured")
                ]
            }

        analysis = state.nlp_analysis
        executor = deps.executor()
        events: list[TraceEvent] = []
        proposals: list[ToolProposal] = []
        results: list[Any] = []
        updates: dict[str, Any] = {}
        retrieved: list[dict[str, Any]] = []
        prior: dict[str, Any] = {}

        for index, step in enumerate(plan.steps):
            agent = deps.team.by_name(step.agent)
            if agent is None:
                events.append(
                    TraceEvent(
                        stage="agents",
                        agent=step.agent,
                        status="error",
                        summary=f"no agent named {step.agent!r}",
                    )
                )
                continue

            instruction = step.instruction or (
                analysis.standalone_query if analysis else state.raw_input
            )

            # --- retrieve, for the agents that read documents -------------
            if step.agent in RETRIEVING_AGENTS and not retrieved:
                search = ToolProposal(
                    tool=ToolName.SEARCH_DOCUMENTS.value,
                    arguments={"query": instruction, "k": deps.settings.rag.retrieval_k},
                    agent=step.agent,
                )
                search_result = await executor.execute(search)
                proposals.append(search)
                results.append(search_result)
                found = search_result.output or {}
                retrieved = found.get("chunks", []) if search_result.ok else []
                sufficient = bool(found.get("evidence_sufficient")) if search_result.ok else False
                reason = found.get("reason") or search_result.error or ""
                events.append(
                    TraceEvent(
                        stage="tools",
                        agent=step.agent,
                        status="ok" if search_result.ok else "error",
                        summary=(
                            f"search_documents -> {len(retrieved)} chunk(s), "
                            f"sufficient={sufficient}"
                        ),
                        latency_ms=search_result.latency_ms,
                        detail={
                            "reason": reason,
                            "stages": executor.last_retrieval_stages,
                            "chunks": retrieved,
                        },
                    )
                )

                # The sufficiency decision has already been made. Asking the
                # agent anyway would get an answer anyway.
                if step.agent == "knowledge" and not sufficient:
                    updates["knowledge_result"] = KnowledgeResult(
                        answer_draft="",
                        evidence_sufficient=False,
                        insufficiency_reason=reason,
                    )
                    events.append(
                        TraceEvent(
                            stage="agents",
                            agent="knowledge",
                            status="skipped",
                            summary=f"not asked to answer: {reason}",
                        )
                    )
                    continue

            # --- existing tasks, for the agent that changes them ----------
            extra: dict[str, Any] = {
                "normalised_times": [
                    t.model_dump() for t in (analysis.normalised_times if analysis else [])
                ]
            }
            if step.agent == "task":
                existing = await deps.tasks.list_all(deps.user_id, limit=25)
                extra["existing_tasks"] = [
                    {"id": str(t.id), "title": t.title, "status": t.status} for t in existing
                ]

            outcome = await agent.run(
                AgentContext(
                    request_id=deps.request_id,
                    instruction=instruction,
                    raw_input=state.raw_input,
                    standalone_query=(analysis.standalone_query if analysis else state.raw_input),
                    intent=analysis.intent if analysis else "",
                    history=state.short_term_context,
                    memories=state.retrieved_long_term_memories,
                    retrieved=retrieved,
                    prior_results=prior,
                    extra=extra,
                )
            )
            events.append(outcome.to_trace())

            if outcome.result is None:
                continue
            prior[step.agent] = outcome.result

            if isinstance(outcome.result, KnowledgeResult):
                result = outcome.result
                if result.evidence_sufficient and not result.citations:
                    # The agent answered but cited nothing. Attach what
                    # retrieval actually returned rather than presenting an
                    # uncited answer as grounded.
                    result = result.model_copy(update={"citations": _citations(retrieved)})
                updates["knowledge_result"] = result
            elif isinstance(outcome.result, AnalysisResult):
                result_a = outcome.result
                if not result_a.citations:
                    result_a = result_a.model_copy(update={"citations": _citations(retrieved)})
                updates["analysis_result"] = result_a
            elif hasattr(outcome.result, "proposals"):
                source = retrieved[0] if retrieved else None
                for offset, proposed in enumerate(outcome.result.proposals):
                    tool_proposal = to_tool_proposal(
                        proposed,
                        request_id=deps.request_id,
                        index=index * 10 + offset,
                        source=source,
                    )
                    tool_result = await executor.execute(tool_proposal)
                    proposals.append(tool_proposal)
                    results.append(tool_result)
                    events.append(
                        TraceEvent(
                            stage="tools",
                            agent="task",
                            status="ok" if tool_result.ok else "error",
                            summary=(
                                f"{tool_proposal.tool} -> "
                                f"{(tool_result.output or {}).get('task_id', 'ok')}"
                                if tool_result.ok
                                else f"{tool_proposal.tool} rejected: {tool_result.error}"
                            ),
                            latency_ms=tool_result.latency_ms,
                            detail={
                                "proposed": tool_proposal.arguments,
                                "reason": proposed.reason,
                                "failure": (
                                    str(tool_result.failure) if tool_result.failure else None
                                ),
                                "result": tool_result.output,
                            },
                        )
                    )
                updates["task_message"] = getattr(outcome.result, "message", "")

        updates["tool_proposals"] = proposals
        updates["tool_results"] = results
        updates["trace"] = events
        return updates

    return run_agents
