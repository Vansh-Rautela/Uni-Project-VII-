"""Stages 1-2: NLP analysis and the ambiguity gate.

**Phase 1 stub.** One structured LLM call stands in for the whole NLP layer.
It is labelled ``source="stub"`` in the analysis and ``status="stub"`` in the
trace so no evaluation can mistake it for the trained models that arrive in
Phase 3. The ambiguity gate exists but never fires yet -- the signals it needs
(classifier entropy, required-slot checks, unresolved references) are Phase 3
work.
"""

from __future__ import annotations

import time
from typing import Any

from app.agents.contracts import NLPAnalysis, Phase1Analysis
from app.core.llm.base import ContractViolationError, LLMUnavailableError, Message
from app.graph.deps import GraphDeps
from app.graph.state import AgentState, NodeFn, TraceEvent

SYSTEM = """You analyse one user request for a document-and-task assistant.

Pick the single intent that best fits. Rewrite the request as a standalone \
query that would make sense with no conversation history -- keep any date \
expression exactly as the user wrote it; never convert it to a calendar date.

If the user is asking for something to be added to their task list, set \
task_title to a short imperative title. Otherwise set it to null."""


def make_understand(deps: GraphDeps) -> NodeFn:
    async def understand(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        llm = deps.registry.for_agent("nlp")

        history = [Message(role=m["role"], content=m["content"]) for m in state.short_term_context]
        try:
            result = await llm.complete_structured(
                schema=Phase1Analysis,
                system=SYSTEM,
                messages=[*history, Message(role="user", content=state.raw_input)],
                max_tokens=512,
            )
        except (ContractViolationError, LLMUnavailableError) as exc:
            # An honest failure beats a guessed intent: downstream treats a
            # missing analysis as "answer from documents and cite nothing".
            return {
                "nlp_analysis": NLPAnalysis(
                    intent="ask_document_question",
                    standalone_query=state.raw_input,
                    source="stub",
                ),
                "trace": [
                    TraceEvent(
                        stage="nlp",
                        status="error",
                        summary=f"analysis failed, defaulting to a document question: {exc}",
                        latency_ms=(time.perf_counter() - started) * 1000,
                        model=llm.name,
                    )
                ],
            }

        parsed = result.value
        analysis = NLPAnalysis(
            intent=parsed.intent,
            standalone_query=parsed.standalone_query or state.raw_input,
            source="stub",
            # Deliberately 0.0: this stub has no calibrated confidence, and
            # inventing one would feed a fake prior to the Supervisor.
            intent_confidence=0.0,
        )
        completion = result.completion
        return {
            "nlp_analysis": analysis,
            "trace": [
                TraceEvent(
                    stage="nlp",
                    status="stub",
                    summary=f"intent={parsed.intent} (single LLM call; real NLP layer is phase 3)",
                    latency_ms=completion.latency_ms,
                    model=completion.model,
                    input_tokens=completion.usage.input_tokens,
                    output_tokens=completion.usage.output_tokens,
                    enforcement=str(completion.enforcement),
                    repair_attempts=completion.repair_attempts,
                    detail={
                        "standalone_query": parsed.standalone_query,
                        "task_title": parsed.task_title,
                        "reason": parsed.reason,
                    },
                )
            ],
        }

    return understand


def make_ambiguity_gate(deps: GraphDeps) -> NodeFn:  # noqa: ARG001
    async def ambiguity_gate(state: AgentState) -> dict[str, Any]:
        analysis = state.nlp_analysis
        return {
            "trace": [
                TraceEvent(
                    stage="clarify",
                    status="stub",
                    summary="ambiguity detection arrives in phase 3; not short-circuiting",
                    detail={"ambiguity_score": analysis.ambiguity_score if analysis else None},
                )
            ]
        }

    return ambiguity_gate
