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
from app.nlp.schema_bridge import Entity

#: Entity labels worth keeping as antecedents for a later turn.
ANTECEDENT_LABELS = (
    Entity.DOCUMENT_REF.value,
    Entity.TASK_REF.value,
    Entity.TASK_TITLE.value,
)


def salient_from_history(history: list[dict[str, str]]) -> list[SalientEntity]:
    """Antecedents carried forward from earlier turns.

    Phase 5 replaces this with tracked salient entities persisted on the
    session. Until then they are recovered from the text of recent user turns,
    which is enough for the common "it"/"that" case.
    """
    from app.nlp.reference import REFERRING

    salient: list[SalientEntity] = []
    for index, turn in enumerate(history):
        if turn.get("role") != "user":
            continue
        content = turn.get("content", "")
        for phrase in _noun_phrases(content):
            if phrase.lower() in REFERRING:
                continue
            label = (
                Entity.DOCUMENT_REF.value
                if any(
                    word in phrase.lower()
                    for word in (
                        "document",
                        "lease",
                        "contract",
                        "report",
                        "notice",
                        "invoice",
                        "agreement",
                        "policy",
                        "nda",
                        "file",
                        ".pdf",
                        ".docx",
                        ".md",
                    )
                )
                else Entity.TASK_REF.value
            )
            salient.append(SalientEntity(label=label, text=phrase, turn_index=index))
    return salient


def _noun_phrases(text: str) -> list[str]:
    """ "the compliance report" and "lease.pdf" -- a deliberately small net."""
    import re

    found = [
        m.group().strip() for m in re.finditer(r"\bthe\s+[\w-]+(?:\s+[\w-]+){0,2}", text, re.I)
    ]
    found += [m.group() for m in re.finditer(r"\b[\w-]+\.(?:pdf|docx|md|txt)\b", text, re.I)]
    return found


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
            salient=salient_from_history(state.short_term_context),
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
