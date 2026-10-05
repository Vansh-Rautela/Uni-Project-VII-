"""The NLP layer: produces `NLPAnalysis` for one turn.

Lifecycle role: stages 2 of the request lifecycle, replacing the Phase 1 stub.
Everything the Supervisor, the agents and the ambiguity gate need about an
utterance is decided here.

Order matters and is not arbitrary:

1. **Intent** -- fine-tuned classifier, with the hybrid LLM fallback when its
   confidence is low.
2. **Entities** -- fine-tuned token classifier.
3. **Reference resolution** -- needs the entities (to find the referring
   expression) and short-term memory (to find the antecedent).
4. **Temporal normalisation** -- runs on the resolved text, because a
   reference may have introduced a date expression. Deterministic; the LLM
   never does this arithmetic.
5. **Ambiguity** -- consumes all of the above, because its three signals are
   classifier entropy, missing slots and unresolved references.

Every stage degrades rather than fails: a missing artifact falls back to the
LLM, and a missing LLM falls back to a rule. The analysis records which path
each field came from, so an evaluation can never confuse a fallback's output
for a trained model's.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from app.agents.contracts import Entity as ContractEntity
from app.agents.contracts import NLPAnalysis, NormalisedTime
from app.core.config import Settings
from app.core.llm.base import BaseLLMClient, Message
from app.core.logging import get_logger
from app.nlp import ambiguity as ambiguity_module
from app.nlp.models import INTENTS, EntityTagger, IntentClassifier, IntentResult, ModelUnavailable
from app.nlp.reference import LLMRewriteResolver, Resolution, RuleResolver, SalientEntity
from app.nlp.schema_bridge import Entity, Span
from app.nlp.temporal import normalise

log = get_logger(__name__)

IntentLiteral = Literal[
    "ask_document_question",
    "extract_information",
    "summarise",
    "compare_documents",
    "create_task",
    "update_task",
    "list_tasks",
    "set_reminder",
    "analyse_tasks",
    "chitchat_or_other",
]


class LLMIntent(BaseModel):
    """Contract for the hybrid fallback. ``Literal`` so a constrained-decoding
    provider cannot invent a class (docs/DECISIONS.md #7)."""

    model_config = ConfigDict(extra="forbid")

    intent: IntentLiteral


FALLBACK_SYSTEM = """Classify this request to a document-and-task assistant \
into exactly one intent.

ask_document_question  an open question answered from a document's content
extract_information    pull one specific fact or field out of a document
summarise              condense a document or a section of one
compare_documents      compare two or more documents
create_task            add a new task or to-do
update_task            change an existing task (status, priority, due date)
list_tasks             show the user's tasks, optionally filtered
set_reminder           attach a reminder to an existing task
analyse_tasks          count or aggregate over tasks
chitchat_or_other      greetings, thanks, questions about you, out of scope"""


@dataclass
class AnalysisTiming:
    intent_ms: float = 0.0
    entities_ms: float = 0.0
    reference_ms: float = 0.0
    temporal_ms: float = 0.0
    total_ms: float = 0.0


@dataclass
class AnalysisOutcome:
    analysis: NLPAnalysis
    timing: AnalysisTiming = field(default_factory=AnalysisTiming)
    detail: dict[str, Any] = field(default_factory=dict)


class NLPAnalyzer:
    def __init__(
        self,
        settings: Settings,
        *,
        classifier: IntentClassifier,
        tagger: EntityTagger,
        llm: BaseLLMClient | None = None,
    ) -> None:
        self._settings = settings
        self._classifier = classifier
        self._tagger = tagger
        self._llm = llm
        self._rule_resolver = RuleResolver()
        self._llm_resolver = LLMRewriteResolver(llm) if llm else None

    # --- intent -----------------------------------------------------------

    async def _classify(self, text: str) -> IntentResult:
        """Fine-tuned first; defer to the LLM only when confidence is low.

        The variant is configurable so ablation 7 can run each in isolation.
        """
        variant = self._settings.ablation.nlp_intent_variant
        threshold = self._settings.nlp.hybrid_confidence_threshold

        if variant in ("finetuned", "hybrid"):
            try:
                result = self._classifier.predict(text)
            except ModelUnavailable as exc:
                log.warning("intent_model_unavailable", error=str(exc))
            else:
                if variant == "finetuned" or result.confidence >= threshold:
                    return result
                deferred = await self._classify_with_llm(text)
                if deferred is not None:
                    deferred.deferred = True
                    deferred.source = "hybrid_llm"
                    # Keep the classifier's distribution: the ambiguity
                    # detector needs a calibrated spread, and a single LLM
                    # label carries none.
                    deferred.distribution = result.distribution
                    return deferred
                return result

        if variant == "llm" or self._llm is not None:
            fallback = await self._classify_with_llm(text)
            if fallback is not None:
                return fallback

        return IntentResult(
            intent="ask_document_question",
            confidence=0.0,
            distribution=dict.fromkeys(INTENTS, 1.0 / len(INTENTS)),
            source="unavailable",
        )

    async def _classify_with_llm(self, text: str) -> IntentResult | None:
        if self._llm is None:
            return None
        started = time.perf_counter()
        try:
            result = await self._llm.complete_structured(
                schema=LLMIntent,
                system=FALLBACK_SYSTEM,
                messages=[Message(role="user", content=text)],
                max_tokens=64,
            )
        except Exception as exc:
            log.warning("intent_llm_unavailable", error=str(exc))
            return None
        return IntentResult(
            intent=result.value.intent,
            confidence=0.0,  # the LLM gives no calibrated score; do not invent one
            distribution={result.value.intent: 1.0},
            source="llm",
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    # --- entities ---------------------------------------------------------

    def _tag(self, text: str) -> tuple[list[Span], str, float]:
        if self._settings.ablation.nlp_entity_variant == "finetuned":
            try:
                result = self._tagger.predict(text)
            except ModelUnavailable as exc:
                log.warning("entity_model_unavailable", error=str(exc))
            else:
                return result.spans, result.source, result.latency_ms
        return [], "unavailable", 0.0

    # --- the whole turn ---------------------------------------------------

    async def analyse(
        self,
        text: str,
        *,
        now: datetime,
        history: list[dict[str, str]] | None = None,
        salient: list[SalientEntity] | None = None,
        timezone: str | None = None,
    ) -> AnalysisOutcome:
        started = time.perf_counter()
        timing = AnalysisTiming()
        history = history or []
        salient = salient or []
        timezone = timezone or self._settings.nlp.default_timezone

        intent_result = await self._classify(text)
        timing.intent_ms = intent_result.latency_ms

        spans, entity_source, timing.entities_ms = self._tag(text)

        resolution = await self._resolve(text, spans, intent_result.intent, salient, history)
        timing.reference_ms = (
            (time.perf_counter() - started) * 1000 - timing.intent_ms - timing.entities_ms
        )

        # Normalise on the *resolved* text: resolution can introduce a date.
        temporal_started = time.perf_counter()
        resolved_spans = (
            spans
            if resolution.standalone_query == text
            else self._tag(resolution.standalone_query)[0]
        )
        normalised: list[NormalisedTime] = []
        unresolved_times: list[str] = []
        for span in resolved_spans:
            if span.label != Entity.DATE_TIME_EXPR.value:
                continue
            outcome = normalise(span.text, now, timezone)
            normalised.append(
                NormalisedTime(
                    expression=outcome.expression,
                    iso=outcome.iso,
                    resolved=outcome.resolved,
                    note=outcome.note,
                )
            )
            if not outcome.resolved:
                unresolved_times.append(span.text)
        timing.temporal_ms = (time.perf_counter() - temporal_started) * 1000

        detected = ambiguity_module.detect(
            intent=intent_result.intent,
            distribution=intent_result.distribution,
            entity_labels=[s.label for s in resolved_spans],
            unresolved_references=resolution.unresolved,
            unresolved_times=unresolved_times,
            threshold=self._settings.nlp.ambiguity_threshold,
        )

        timing.total_ms = (time.perf_counter() - started) * 1000
        analysis = NLPAnalysis(
            intent=intent_result.intent,
            intent_confidence=intent_result.confidence,
            entities=[
                ContractEntity(
                    label=s.label,
                    text=s.text,
                    start=s.start,
                    end=s.end,
                )
                for s in spans
            ],
            normalised_times=normalised,
            standalone_query=resolution.standalone_query,
            unresolved_references=resolution.unresolved,
            ambiguity_score=detected.score,
            missing_slots=detected.missing_slots,
            clarification_question=detected.clarification_question,
            source=_source_label(intent_result.source),
        )
        return AnalysisOutcome(
            analysis=analysis,
            timing=timing,
            detail={
                "intent_source": intent_result.source,
                "intent_deferred_to_llm": intent_result.deferred,
                "entity_source": entity_source,
                "reference_method": resolution.method,
                "references_resolved": resolution.resolved,
                "reference_note": resolution.note,
                "ambiguity_reasons": detected.reasons,
                "entropy": detected.entropy,
                "unresolved_times": unresolved_times,
            },
        )

    async def _resolve(
        self,
        text: str,
        spans: list[Span],
        intent: str,
        salient: list[SalientEntity],
        history: list[dict[str, str]],
    ) -> Resolution:
        if not self._settings.ablation.reference_resolution:
            return Resolution(standalone_query=text, method="disabled")
        resolution = await self._rule_resolver.resolve(text, spans, intent, salient, history)
        # The rule resolver handles pronouns with a clear antecedent; ellipsis
        # ("do the same for the renewal") is where the rewrite earns its cost,
        # so it is tried only when the rule left something unresolved.
        if resolution.unresolved and self._llm_resolver is not None and history:
            rewritten = await self._llm_resolver.resolve(text, spans, intent, salient, history)
            if rewritten.changed and not rewritten.unresolved:
                return rewritten
        return resolution


def _source_label(intent_source: str) -> str:
    return {
        "finetuned": "finetuned",
        "hybrid_llm": "hybrid",
        "llm": "llm",
        "unavailable": "stub",
    }.get(intent_source, "stub")
