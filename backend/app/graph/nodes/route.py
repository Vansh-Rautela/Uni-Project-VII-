"""Stage 5: supervisor routing.

**Built in Phase 6.** The fixed intent-to-agent map is gone. The Supervisor is
a real agent with its own prompt and its own model, holding no tools, and it
receives the classifier's intent as a *prior* it may override.

Every override is recorded. The override rate is a measurement in both
directions: a Supervisor that overrides constantly means the classifier is
wrong, and one that never overrides is not adding anything over the map it
replaced.

If the Supervisor's model is unavailable or it breaks its contract, routing
falls back to the deterministic map and labels itself ``source="map"`` -- so a
fallback is never counted as a decision the Supervisor made.
"""

from __future__ import annotations

from typing import Any

from app.agents.base import AgentContext
from app.agents.contracts import Intent, RoutingPlan, RoutingStep
from app.agents.supervisor import (
    fallback_plan,
    ground_undated_task,
    plan_from_decision,
    recover_empty_plan,
)
from app.graph.deps import GraphDeps
from app.graph.state import AgentState, NodeFn, TraceEvent


def make_route(deps: GraphDeps) -> NodeFn:
    async def route(state: AgentState) -> dict[str, Any]:
        analysis = state.nlp_analysis
        intent = analysis.intent if analysis else Intent.ASK_DOCUMENT_QUESTION.value
        instruction = (analysis.standalone_query if analysis else "") or state.raw_input

        # Ablation 6: one agent holding the union of every allowlist, with no
        # routing decision at all. The comparison the multi-agent design has
        # to beat.
        if not deps.settings.ablation.multi_agent:
            plan = RoutingPlan(
                steps=[RoutingStep(agent="knowledge", instruction=instruction)],
                rationale="single-agent baseline (ablation): no supervisor",
                source="stub",
            )
            return {
                "routing_plan": plan,
                "trace": [
                    TraceEvent(
                        stage="route",
                        agent="supervisor",
                        status="skipped",
                        summary="single-agent baseline (ablation)",
                    )
                ],
            }

        team = deps.team
        if team is None:
            plan = fallback_plan(intent, instruction)
            return {
                "routing_plan": plan,
                "trace": [
                    TraceEvent(
                        stage="route",
                        agent="supervisor",
                        status="stub",
                        summary=plan.rationale,
                        detail={
                            "steps": [s.model_dump() for s in plan.steps],
                            "source": plan.source,
                        },
                    )
                ],
            }

        document_count = await _document_count(deps)
        has_resolved_date = bool(
            analysis and any(t.resolved for t in analysis.normalised_times)
        )

        def grounded(plan: RoutingPlan) -> tuple[RoutingPlan, bool]:
            # DECISIONS #104: an undated task request looks in the documents
            # first. Decided from the normaliser's output, not by the model.
            if not deps.settings.ablation.multi_agent:
                return plan, False
            updated = ground_undated_task(
                plan,
                intent,
                instruction,
                has_resolved_date=has_resolved_date,
                document_count=document_count,
            )
            return (updated, True) if updated is not None else (plan, False)

        outcome = await team.supervisor.run(
            AgentContext(
                request_id=deps.request_id,
                instruction=instruction,
                raw_input=state.raw_input,
                standalone_query=instruction,
                intent=intent,
                history=state.short_term_context,
                memories=state.retrieved_long_term_memories,
                extra={
                    "intent_confidence": analysis.intent_confidence if analysis else 0.0,
                    "document_count": document_count,
                },
            )
        )

        if outcome.result is None:
            plan, lookup_added = grounded(fallback_plan(intent, instruction))
            event = outcome.to_trace("route")
            event.summary = f"{outcome.summary}; fell back to the intent map"
            event.detail = {
                **event.detail,
                "fallback": True,
                "steps": [s.model_dump() for s in plan.steps],
                "source": plan.source,
                "lookup_added": lookup_added,
            }
            return {"routing_plan": plan, "trace": [event]}

        plan = plan_from_decision(outcome.result)

        # DECISIONS #77/#88/#103: "no agent is needed" is an explicit, explained
        # decision, not an empty list. An empty plan with no override reason,
        # or one that says agents are needed and names none, has dropped the
        # request rather than decided about it. The map wins, and the
        # disagreement is recorded.
        recovered = recover_empty_plan(
            outcome.result,
            plan,
            intent,
            instruction,
            intent_confidence=analysis.intent_confidence if analysis else 0.0,
        )
        dropped = recovered is not None
        if recovered is not None:
            plan = recovered
        plan, lookup_added = grounded(plan)

        event = outcome.to_trace("route")
        event.detail = {
            **event.detail,
            "intent_prior": intent,
            "intent_confidence": analysis.intent_confidence if analysis else 0.0,
            "agrees_with_intent": outcome.result.agrees_with_intent,
            "override_reason": outcome.result.override_reason,
            "needs_agents": outcome.result.needs_agents,
            "rationale": outcome.result.rationale,
            "steps": [s.model_dump() for s in plan.steps],
            "source": plan.source,
            "empty_plan_overridden": dropped,
            "lookup_added": lookup_added,
        }
        if lookup_added:
            event.summary = f"{event.summary}; knowledge lookup added before an undated task"
        if dropped:
            event.summary = f"{event.summary}; empty plan replaced from the intent map"
        return {"routing_plan": plan, "trace": [event]}

    return route


async def _document_count(deps: GraphDeps) -> int:
    """Whether the user has documents at all changes what routing makes sense:
    a document question with an empty corpus is not a document question."""
    try:
        return len(await deps.documents.list_all(deps.user_id))
    except Exception:
        return 0
