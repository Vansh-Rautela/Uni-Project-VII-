"""The Supervisor: decides which agents run, and in what order.

Lifecycle role: stage 5. It holds **no tools** -- it routes and nothing else,
so a routing mistake can never also be a write.

The classifier's intent arrives as a **prior**, not as an instruction. The
Supervisor can see things the classifier cannot: the conversation, the
recalled memories, whether any documents exist. When it disagrees it must say
why, because an unexplained override is indistinguishable from a mistake, and
the override rate is itself a measurement -- a Supervisor that overrides
constantly means the classifier is wrong, and one that never overrides means
it is not adding anything.

It also decides when *no* agent is needed. "Hello" should cost nothing.
"""

from __future__ import annotations

from app.agents.base import Agent, AgentContext, render_memories
from app.agents.contracts import INTENT_TO_AGENT, Intent, RoutingPlan, SupervisorDecision
from app.core.llm.base import Message

SYSTEM = """You route a user's request to the specialised agents that should \
handle it. You do not answer the request yourself and you call no tools.

The agents:
  knowledge  reads the user's uploaded documents and answers from them
  task       creates, updates, lists tasks and sets reminders
  analysis   compares documents, summarises, computes statistics over tasks

You are given an intent from a classifier along with its confidence. Treat it \
as a strong prior, not an instruction. You can see things it cannot -- the \
conversation so far, what the user has told you about themselves, whether any \
documents exist. If you disagree, set agrees_with_intent to false and give a \
one-sentence override_reason.

Set needs_agents to false for greetings, thanks, questions about what you can \
do, and anything outside documents and tasks. Those need no agent at all.

A request that reads a document *and* acts on what it finds needs two steps, \
in that order: the knowledge or analysis step first, then the task step. Give \
each step a short instruction naming what that agent should do."""


class SupervisorAgent(Agent[SupervisorDecision]):
    name = "supervisor"
    system = SYSTEM
    contract = SupervisorDecision
    max_tokens = 600

    def build_messages(self, context: AgentContext) -> list[Message]:
        prior = context.extra.get("intent_confidence", 0.0)
        documents = context.extra.get("document_count", 0)
        history = "\n".join(f"{t['role']}: {t['content']}" for t in context.history[-4:])
        parts = [render_memories(context.memories)]
        if history:
            parts.append(f"<conversation>\n{history}\n</conversation>\n\n")
        parts.append(
            f"Classifier intent: {context.intent} (confidence {prior:.2f})\n"
            f"Documents the user has uploaded: {documents}\n\n"
            f"Request: {context.raw_input}\n"
            f"Resolved form: {context.standalone_query}"
        )
        return [Message(role="user", content="".join(parts))]

    def describe(self, result: SupervisorDecision) -> str:
        if not result.needs_agents:
            return "no agent needed"
        agents = " -> ".join(step.agent for step in result.steps)
        suffix = " (overrode the intent prior)" if not result.agrees_with_intent else ""
        return f"routing to {agents}{suffix}"


def plan_from_decision(decision: SupervisorDecision) -> RoutingPlan:
    return RoutingPlan(
        steps=decision.steps if decision.needs_agents else [],
        rationale=decision.rationale,
        overrode_intent_prior=not decision.agrees_with_intent,
        override_reason=decision.override_reason,
        source="llm",
    )


def fallback_plan(intent: str, instruction: str) -> RoutingPlan:
    """The deterministic intent-to-agent map.

    Used when the Supervisor's model is unavailable or breaks its contract.
    Falling back to the map is better than failing the request, and labelling
    it ``source="map"`` keeps it from being counted as a routing decision the
    Supervisor made.
    """
    from app.agents.contracts import RoutingStep

    try:
        agent = INTENT_TO_AGENT[Intent(intent)]
    except (ValueError, KeyError):
        agent = "knowledge"
    steps = (
        [
            RoutingStep(
                agent=agent,
                instruction=instruction,
                reason=f"intent {intent} maps to the {agent} agent",
            )
        ]
        if agent
        else []
    )
    return RoutingPlan(
        steps=steps,
        rationale=f"supervisor unavailable; fell back to the intent map for {intent}",
        source="map",
    )
