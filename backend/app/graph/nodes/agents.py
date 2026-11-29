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
* **Steps chain through ids the executor produced, not ids the model
  invented.** A reminder for a task created earlier in the same request takes
  its ``task_id`` from the create step's *result* (DECISIONS #82). The model
  cannot know that id, so asking it to supply one would invite a guess.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timedelta
from typing import Any

from app.agents.base import AgentContext
from app.agents.contracts import AnalysisResult, Citation, KnowledgeResult, TaskProposal
from app.graph.deps import GraphDeps
from app.graph.state import AgentState, NodeFn, TraceEvent
from app.tools.schemas import ToolName, ToolProposal

#: Agents that read documents before they do anything else.
RETRIEVING_AGENTS = ("knowledge", "analysis")

#: Intents whose evidence is the task table, not the document corpus. The
#: Analysis agent skips retrieval for these: searching documents for "how many
#: open tasks do I have" costs an embedding round-trip and can only put
#: irrelevant passages in front of the agent (DECISIONS #84).
TASK_DATA_INTENTS = frozenset({"analyse_tasks", "list_tasks"})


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


#: What an agent writes when it means "the task this request just created".
LAST_CREATED = "$last_created"


#: The request asks for a reminder (DECISIONS #107).
_REMIND = re.compile(r"\bremind", re.I)
_WORD_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "seven": 7}
_OFFSET = re.compile(
    r"\b(?:the\s+(day|week)\s+before|(\d+|a|an|one|two|three|four|five|seven)\s+"
    r"(hour|hours|day|days|week|weeks)\s+(?:before|earlier|ahead))\b",
    re.I,
)


def wants_reminder(text: str) -> bool:
    return bool(_REMIND.search(text or ""))


def reminder_offset(text: str) -> timedelta | None:
    """"the day before", "2 days before", "a week before" -> a timedelta.

    Relative-to-deadline reminders are date arithmetic, which the model is told
    never to do; the normaliser cannot resolve them either, because their anchor
    is a due date that only exists once the task does. So they are computed here,
    from the due date the create step actually stored.
    """
    m = _OFFSET.search(text or "")
    if not m:
        return None
    if m.group(1):
        return timedelta(days=7 if m.group(1).lower() == "week" else 1)
    raw, unit = m.group(2).lower(), m.group(3).lower()
    n = int(raw) if raw.isdigit() else _WORD_NUM.get(raw, 1)
    if unit.startswith("hour"):
        return timedelta(hours=n)
    return timedelta(days=n * (7 if unit.startswith("week") else 1))


def _remind_at(due_at: str | None, offset: timedelta | None) -> str | None:
    if not due_at or offset is None:
        return None
    try:
        due = datetime.fromisoformat(str(due_at).replace("Z", "+00:00"))
    except ValueError:
        return None
    return (due - offset).isoformat()


def resolve_task_id(raw: str | None, created: list[str]) -> tuple[str, bool]:
    """Turn whatever the agent wrote into a task id the executor can use.

    A real UUID is honoured as-is -- the agent is shown the user's existing
    tasks and may legitimately name one. Anything else (the sentinel, a blank,
    a title it echoed back) falls through to the task this request created,
    because that is the only id the agent could not have known. Returns the id
    and whether it was substituted, so the trace can show the substitution.
    """
    if raw:
        try:
            uuid.UUID(raw)
        except (ValueError, AttributeError, TypeError):
            pass
        else:
            return raw, False
    return (created[-1] if created else ""), bool(created)


def to_tool_proposal(
    proposal: TaskProposal,
    *,
    request_id: str,
    index: int,
    source: dict[str, Any] | None,
    created_task_ids: list[str] | None = None,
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
        task_id, _ = resolve_task_id(proposal.task_id, created_task_ids or [])
        arguments = {"task_id": task_id}
        for field in ("title", "status", "priority", "notes"):
            value = getattr(proposal, field, None)
            if value:
                arguments[field] = value
        if proposal.due_at:
            arguments["due_at"] = proposal.due_at
    elif proposal.tool == ToolName.SET_REMINDER.value:
        task_id, _ = resolve_task_id(proposal.task_id, created_task_ids or [])
        arguments = {"task_id": task_id, "remind_at": proposal.remind_at or ""}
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
        #: Ids the executor produced in this request, in creation order. A
        #: later step chains off these rather than off a model-supplied id.
        created_task_ids: list[str] = []
        #: Due date each created task was stored with, for reminder offsets.
        created_due: dict[str, Any] = {}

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
            reads_documents = step.agent in RETRIEVING_AGENTS and not (
                step.agent == "analysis" and analysis and analysis.intent in TASK_DATA_INTENTS
            )
            if reads_documents and not retrieved:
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

            # --- concrete data, for the agent that analyses it ------------
            # The Analysis agent reports numbers; it does not compute them.
            # The aggregate is fetched here, deterministically, so a finding
            # can only ever restate a figure SQL produced (DECISIONS #83).
            if step.agent == "analysis" and (analysis and analysis.intent == "analyse_tasks"):
                stats_proposal = ToolProposal(
                    tool=ToolName.TASK_STATS.value,
                    arguments={"metric": "count_by_status"},
                    agent="analysis",
                )
                stats_result = await executor.execute(stats_proposal)
                proposals.append(stats_proposal)
                results.append(stats_result)
                events.append(
                    TraceEvent(
                        stage="tools",
                        agent="analysis",
                        status="ok" if stats_result.ok else "error",
                        summary=(
                            f"task_stats -> {(stats_result.output or {}).get('total', 0)} task(s)"
                            if stats_result.ok
                            else f"task_stats failed: {stats_result.error}"
                        ),
                        latency_ms=stats_result.latency_ms,
                        detail={"result": stats_result.output},
                    )
                )

            # --- existing tasks, for the agent that changes them ----------
            extra: dict[str, Any] = {
                "normalised_times": [
                    t.model_dump() for t in (analysis.normalised_times if analysis else [])
                ]
            }
            if step.agent == "analysis":
                for earlier in reversed(results):
                    if earlier.tool == ToolName.TASK_STATS.value and earlier.ok:
                        extra["task_stats"] = earlier.output
                        break
            if step.agent == "task":
                extra["created_this_request"] = list(created_task_ids)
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
                offset_td = reminder_offset(state.raw_input)
                for offset, proposed in enumerate(outcome.result.proposals):
                    tool_proposal = to_tool_proposal(
                        proposed,
                        request_id=deps.request_id,
                        index=index * 10 + offset,
                        source=source,
                        created_task_ids=created_task_ids,
                    )
                    if tool_proposal.tool == ToolName.SET_REMINDER.value and offset_td:
                        computed = _remind_at(
                            created_due.get(str(tool_proposal.arguments.get("task_id"))),
                            offset_td,
                        )
                        if computed:
                            tool_proposal.arguments["remind_at"] = computed
                    chained = tool_proposal.tool in {
                        ToolName.UPDATE_TASK.value,
                        ToolName.SET_REMINDER.value,
                    } and tool_proposal.arguments.get("task_id") != (proposed.task_id or "")
                    tool_result = await executor.execute(tool_proposal)
                    if tool_result.ok and tool_proposal.tool == ToolName.CREATE_TASK.value:
                        new_id = (tool_result.output or {}).get("task_id")
                        if new_id:
                            created_task_ids.append(str(new_id))
                            created_due[str(new_id)] = tool_proposal.arguments.get("due_at")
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
                                "chained_from_earlier_step": chained,
                                "result": tool_result.output,
                            },
                        )
                    )
                # DECISIONS #107: the user asked for a reminder and the model did
                # not propose one (or proposed one that failed). If the offset
                # and the due date are both known, the reminder is computed and
                # proposed here; the executor still validates it.
                reminded = any(
                    p.tool == ToolName.SET_REMINDER.value and r.ok
                    for p, r in zip(proposals, results, strict=False)
                )
                completed_remind_at = (
                    _remind_at(created_due.get(created_task_ids[-1]), offset_td)
                    if created_task_ids
                    else None
                )
                if wants_reminder(state.raw_input) and not reminded and completed_remind_at:
                    added = ToolProposal(
                        tool=ToolName.SET_REMINDER.value,
                        arguments={
                            "task_id": created_task_ids[-1],
                            "remind_at": completed_remind_at,
                        },
                        idempotency_key=f"{deps.request_id}:set_reminder:{index * 10 + 9}",
                        agent="task",
                    )
                    added_result = await executor.execute(added)
                    proposals.append(added)
                    results.append(added_result)
                    events.append(
                        TraceEvent(
                            stage="tools",
                            agent="task",
                            status="ok" if added_result.ok else "error",
                            summary=(
                                "set_reminder (requested, not proposed) -> "
                                + ("ok" if added_result.ok else str(added_result.error))
                            ),
                            latency_ms=added_result.latency_ms,
                            detail={
                                "proposed": added.arguments,
                                "added_by": "reminder_offset_rule",
                            },
                        )
                    )
                updates["task_message"] = getattr(outcome.result, "message", "")

        updates["tool_proposals"] = proposals
        updates["tool_results"] = results
        updates["trace"] = events
        return updates

    return run_agents
