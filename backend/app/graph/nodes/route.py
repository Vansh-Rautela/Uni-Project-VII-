"""Stage 4: supervisor routing.

**Phase 1 stub.** Routing is the deterministic intent-to-agent map, with no
LLM call and no override. The real Supervisor -- which takes the classifier's
confidence as a *prior*, may override it with a recorded reason, and can emit
multi-step plans -- is Phase 6.
"""

from __future__ import annotations

from typing import Any

from app.agents.contracts import INTENT_TO_AGENT, Intent, RoutingPlan, RoutingStep
from app.graph.deps import GraphDeps
from app.graph.state import AgentState, NodeFn, TraceEvent


def make_route(deps: GraphDeps) -> NodeFn:
    async def route(state: AgentState) -> dict[str, Any]:
        analysis = state.nlp_analysis
        intent = Intent(analysis.intent) if analysis else Intent.ASK_DOCUMENT_QUESTION
        agent = INTENT_TO_AGENT[intent]

        if not deps.settings.ablation.multi_agent:
            # Ablation 6: one agent holding every tool, no routing decision.
            plan = RoutingPlan(
                steps=[RoutingStep(agent="knowledge", instruction=state.raw_input)],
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

        steps = (
            [
                RoutingStep(
                    agent=agent,
                    instruction=analysis.standalone_query if analysis else state.raw_input,
                    reason=f"intent {intent.value} maps to the {agent} agent",
                )
            ]
            if agent
            else []
        )
        plan = RoutingPlan(
            steps=steps,
            rationale=(
                f"deterministic intent->agent map for {intent.value}"
                if steps
                else f"{intent.value} needs no agent"
            ),
            source="stub",
        )
        return {
            "routing_plan": plan,
            "trace": [
                TraceEvent(
                    stage="route",
                    agent="supervisor",
                    status="stub",
                    summary=(
                        f"{intent.value} -> {agent or 'no agent'} "
                        "(fixed map; real supervisor is phase 6)"
                    ),
                    detail={"steps": [s.model_dump() for s in steps]},
                )
            ],
        }

    return route
