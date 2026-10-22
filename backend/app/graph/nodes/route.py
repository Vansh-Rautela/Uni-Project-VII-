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
from app.agents.supervisor import fallback_plan, plan_from_decision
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
                        detail={"steps": [s.model_dump() for s in plan.steps]},
                    )
                ],
            }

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
                    "document_count": await _document_count(deps),
                },
            )
        )

        if outcome.result is None:
            plan = fallback_plan(intent, instruction)
            event = outcome.to_trace("route")
            event.summary = f"{outcome.summary}; fell back to the intent map"
            event.detail = {
                **event.detail,
                "fallback": True,
                "steps": [s.model_dump() for s in plan.steps],
            }
            return {"routing_plan": plan, "trace": [event]}

        plan = plan_from_decision(outcome.result)

        # DECISIONS #77: "no agent is needed" is an explicit decision, not an
        # empty list. A Supervisor that returns no steps while the classifier
        # is confident the request needs one, and gives no override reason,
        # has dropped the request rather than decided about it. The map wins,
        # and the disagreement is recorded (DECISIONS #88).
        dropped = False
        if not plan.steps and not outcome.result.override_reason:
            mapped = fallback_plan(intent, instruction)
            if mapped.steps:
                dropped = True
                plan = mapped.model_copy(
                    update={
                        "rationale": (
                            f"supervisor returned no steps for intent {intent} without an "
                            "override reason; used the intent map"
                        )
                    }
                )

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
            "empty_plan_overridden": dropped,
        }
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
