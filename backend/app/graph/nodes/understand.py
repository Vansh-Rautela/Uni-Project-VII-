"""Stages 2-3: NLP analysis and the ambiguity gate.

**Built in Phase 3.** The Phase 1 stub -- one LLM call standing in for the
whole layer -- is gone. This node now runs the fine-tuned intent classifier
with its hybrid LLM fallback, the fine-tuned entity tagger, reference
resolution against short-term memory, deterministic temporal normalisation,
and ambiguity detection.

The ambiguity gate is no longer inert: when the score clears the configured
threshold the lifecycle short-circuits to a clarifying question and no agent
runs, no tool is proposed and nothing is written. Asking is cheaper than
guessing wrong about a state change.

If the artifacts are missing the node degrades to the LLM path and says so in
the trace, rather than failing the request.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from app.agents.contracts import NLPAnalysis
from app.graph.deps import GraphDeps
from app.graph.state import AgentState, NodeFn, TraceEvent
from app.nlp.reference import SalientEntity


def salient_from_state(state: AgentState) -> list[SalientEntity]:
    """Antecedents tracked at write time, not re-derived from text.

    Phase 3 recovered these with a regex over recent messages. That worked for
    "the compliance report" and failed for anything the pattern did not
    anticipate; tracking them when the tagger finds them is both cheaper and
    more accurate.
    """
    return [
        SalientEntity(
            label=row["label"], text=row["text"], turn_index=int(row.get("turn_index", 0))
        )
        for row in state.salient_entities
    ]


def make_understand(deps: GraphDeps) -> NodeFn:
    async def understand(state: AgentState) -> dict[str, Any]:
        if deps.analyzer is None:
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
                        summary="no NLP analyzer configured; defaulting to a document question",
                    )
                ],
            }

        outcome = await deps.analyzer.analyse(
            state.raw_input,
            now=datetime.now(UTC),
            history=state.short_term_context,
            salient=salient_from_state(state),
            timezone=deps.settings.nlp.default_timezone,
        )
        analysis = outcome.analysis
        detail = outcome.detail

        summary = (
            f"intent={analysis.intent} ({analysis.intent_confidence:.2f}, "
            f"{detail['intent_source']}), {len(analysis.entities)} entit(ies), "
            f"ambiguity {analysis.ambiguity_score:.2f}"
        )
        return {
            "nlp_analysis": analysis,
            "trace": [
                TraceEvent(
                    stage="nlp",
                    status="ok" if detail["intent_source"] != "unavailable" else "error",
                    summary=summary,
                    latency_ms=outcome.timing.total_ms,
                    model=detail["intent_source"],
                    detail={
                        "standalone_query": analysis.standalone_query,
                        "entities": [e.model_dump() for e in analysis.entities],
                        "normalised_times": [t.model_dump() for t in analysis.normalised_times],
                        "timing_ms": {
                            "intent": round(outcome.timing.intent_ms, 2),
                            "entities": round(outcome.timing.entities_ms, 2),
                            "reference": round(outcome.timing.reference_ms, 2),
                            "temporal": round(outcome.timing.temporal_ms, 2),
                        },
                        **detail,
                    },
                )
            ],
        }

    return understand


def make_ambiguity_gate(deps: GraphDeps) -> NodeFn:
    async def ambiguity_gate(state: AgentState) -> dict[str, Any]:
        analysis = state.nlp_analysis
        threshold = deps.settings.nlp.ambiguity_threshold

        if analysis is None or analysis.ambiguity_score < threshold:
            return {
                "trace": [
                    TraceEvent(
                        stage="clarify",
                        status="ok",
                        summary=(
                            f"ambiguity {analysis.ambiguity_score:.2f} < {threshold:.2f}; "
                            "proceeding"
                            if analysis
                            else "no analysis; proceeding"
                        ),
                    )
                ]
            }

        question = analysis.clarification_question or (
            "Could you say a little more about what you need?"
        )
        # Short-circuit: no agent runs, no tool is proposed, nothing is
        # written. The conditional edge in build.py routes straight to respond.
        return {
            "clarification_question": question,
            "trace": [
                TraceEvent(
                    stage="clarify",
                    status="ok",
                    summary=(
                        f"ambiguity {analysis.ambiguity_score:.2f} >= {threshold:.2f}; "
                        "asking instead of guessing"
                    ),
                    detail={
                        "question": question,
                        "missing_slots": analysis.missing_slots,
                        "unresolved_references": analysis.unresolved_references,
                    },
                )
            ],
        }

    return ambiguity_gate
