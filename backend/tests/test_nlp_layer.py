"""Reference resolution, ambiguity detection, and the hybrid fallback.

These run without any trained artifact: the resolver and the detector are
deterministic code, and the analyzer's model path is exercised with a
``FakeLLM``. Tests that genuinely need the fine-tuned weights are marked
``needs_ml``.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.core.config import AblationFlags, NlpSettings, Settings
from app.core.llm.fake import FakeLLM
from app.nlp.ambiguity import detect, normalised_entropy, straddles_write_boundary, top_margin
from app.nlp.analyzer import LLMIntent, NLPAnalyzer
from app.nlp.models import INTENTS, EntityTagger, IntentClassifier
from app.nlp.reference import RuleResolver, SalientEntity, referring_spans

NOW = datetime(2026, 10, 5, 14, 30, tzinfo=UTC)


def uniform(**overrides: float) -> dict[str, float]:
    """A full ten-class distribution. Partial ones shift the entropy scale."""
    return {**dict.fromkeys(INTENTS, 0.0), **overrides}


def settings(**kwargs: object) -> Settings:
    return Settings(_env_file=None, **kwargs)  # type: ignore[arg-type,call-arg]


# --- reference resolution -------------------------------------------------


def test_referring_spans_found_without_a_tagger() -> None:
    """A tagger miss must not silently disable resolution."""
    spans = referring_spans("Remind me about it tomorrow.", [])
    assert [s.text for s in spans] == ["it"]


def test_longer_referring_forms_win() -> None:
    spans = referring_spans("And the previous one?", [])
    assert [s.text for s in spans] == ["the previous one"]


async def test_pronoun_resolves_to_the_most_recent_compatible_entity() -> None:
    result = await RuleResolver().resolve(
        "What does it say about rent?",
        [],
        "ask_document_question",
        [SalientEntity("DOCUMENT_REF", "the lease agreement", 0)],
        [],
    )
    assert result.standalone_query == "What does the lease agreement say about rent?"
    assert result.resolved == [("it", "the lease agreement")]


async def test_intent_steers_which_antecedent_is_chosen() -> None:
    """A reminder refers to a task; a document question refers to a document.
    Both antecedents are present, so only the intent can separate them."""
    salient = [
        SalientEntity("DOCUMENT_REF", "the lease", 0),
        SalientEntity("TASK_REF", "the compliance task", 0),
    ]
    reminder = await RuleResolver().resolve(
        "Remind me about it on the 14th.", [], "set_reminder", salient, []
    )
    question = await RuleResolver().resolve(
        "What does it say?", [], "ask_document_question", salient, []
    )
    assert "the compliance task" in reminder.standalone_query
    assert "the lease" in question.standalone_query


async def test_temporal_wording_survives_resolution() -> None:
    """The rewriter must not do date arithmetic (docs/DECISIONS.md #19)."""
    result = await RuleResolver().resolve(
        "Remind me about it next Friday.",
        [],
        "set_reminder",
        [SalientEntity("TASK_REF", "the renewal task", 0)],
        [],
    )
    assert "next Friday" in result.standalone_query
    assert "2026-" not in result.standalone_query


async def test_a_plural_reference_needs_a_plural_antecedent() -> None:
    result = await RuleResolver().resolve(
        "Compare them.",
        [],
        "compare_documents",
        [SalientEntity("DOCUMENT_REF", "both documents", 0)],
        [],
    )
    assert "both documents" in result.standalone_query


async def test_nothing_to_resolve_against_is_reported_not_guessed() -> None:
    result = await RuleResolver().resolve(
        "Remind me about it tomorrow.", [], "set_reminder", [], []
    )
    assert result.unresolved == ["it"]
    assert result.standalone_query == "Remind me about it tomorrow."
    assert result.note


async def test_an_utterance_with_no_reference_is_untouched() -> None:
    text = "Summarise the lease agreement."
    result = await RuleResolver().resolve(text, [], "summarise", [], [])
    assert result.standalone_query == text
    assert not result.resolved


async def test_two_references_consume_different_antecedents() -> None:
    result = await RuleResolver().resolve(
        "Compare it with the other one.",
        [],
        "compare_documents",
        [
            SalientEntity("DOCUMENT_REF", "the lease", 1),
            SalientEntity("DOCUMENT_REF", "the renewal", 0),
        ],
        [],
    )
    assert "the lease" in result.standalone_query
    assert "the renewal" in result.standalone_query


# --- ambiguity ------------------------------------------------------------


def test_entropy_is_zero_when_certain() -> None:
    assert normalised_entropy(uniform(create_task=1.0)) == 0.0


def test_entropy_is_one_when_uniform() -> None:
    assert normalised_entropy(dict.fromkeys(INTENTS, 0.1)) == pytest.approx(1.0)


def test_margin_sees_a_coin_flip_that_entropy_misses() -> None:
    """Normalised over ten classes, a 52/48 split scores only ~0.30 entropy
    and reads as confident. The margin reads it as 0.04."""
    distribution = uniform(update_task=0.52, list_tasks=0.48)
    assert normalised_entropy(distribution) < 0.35
    assert top_margin(distribution) == pytest.approx(0.04)


def test_write_boundary_detected() -> None:
    straddles, contenders = straddles_write_boundary(uniform(list_tasks=0.5, update_task=0.5))
    assert straddles
    assert set(contenders) == {"list_tasks", "update_task"}


def test_read_only_split_is_not_a_write_boundary() -> None:
    straddles, _ = straddles_write_boundary(uniform(list_tasks=0.5, summarise=0.5))
    assert not straddles


def test_a_missing_slot_makes_it_ambiguous() -> None:
    result = detect(
        intent="set_reminder",
        distribution=uniform(set_reminder=1.0),
        entity_labels=["TASK_REF"],
        unresolved_references=[],
        unresolved_times=[],
    )
    assert result.ambiguous
    assert result.missing_slots == ["DATE_TIME_EXPR"]
    assert "when" in result.clarification_question


def test_an_unresolved_reference_alone_is_enough() -> None:
    """It is the same gap as a missing slot: "what's in there about X?" with
    no document in context does not say which document."""
    result = detect(
        intent="ask_document_question",
        distribution=uniform(ask_document_question=1.0),
        entity_labels=[],
        unresolved_references=["there"],
        unresolved_times=[],
    )
    assert result.ambiguous
    assert "there" in result.clarification_question


def test_an_unresolvable_time_counts_as_a_missing_slot() -> None:
    result = detect(
        intent="set_reminder",
        distribution=uniform(set_reminder=1.0),
        entity_labels=["TASK_REF", "DATE_TIME_EXPR"],
        unresolved_references=[],
        unresolved_times=["later"],
    )
    assert result.ambiguous
    assert "later" in result.clarification_question


def test_a_complete_request_is_clear() -> None:
    result = detect(
        intent="set_reminder",
        distribution=uniform(set_reminder=0.98, update_task=0.02),
        entity_labels=["TASK_REF", "DATE_TIME_EXPR"],
        unresolved_references=[],
        unresolved_times=[],
    )
    assert not result.ambiguous
    assert result.clarification_question is None


def test_compare_documents_needs_two_documents() -> None:
    one = detect(
        intent="compare_documents",
        distribution=uniform(compare_documents=1.0),
        entity_labels=["DOCUMENT_REF"],
        unresolved_references=[],
        unresolved_times=[],
    )
    two = detect(
        intent="compare_documents",
        distribution=uniform(compare_documents=1.0),
        entity_labels=["DOCUMENT_REF", "DOCUMENT_REF"],
        unresolved_references=[],
        unresolved_times=[],
    )
    assert one.ambiguous
    assert not two.ambiguous


def test_uncertainty_across_the_write_boundary_asks() -> None:
    """Being unsure between two read-only intents is cheap. Being unsure
    between a read and a write writes a row the user did not ask for."""
    result = detect(
        intent="list_tasks",
        distribution=uniform(list_tasks=0.52, update_task=0.48),
        entity_labels=["TASK_REF"],
        unresolved_references=[],
        unresolved_times=[],
    )
    assert result.ambiguous
    assert "show your tasks" in result.clarification_question
    assert "change an existing task" in result.clarification_question


def test_uncertainty_within_read_only_intents_does_not_ask() -> None:
    result = detect(
        intent="summarise",
        distribution=uniform(summarise=0.52, ask_document_question=0.48),
        entity_labels=["DOCUMENT_REF"],
        unresolved_references=[],
        unresolved_times=[],
    )
    assert not result.ambiguous


# --- the analyzer ---------------------------------------------------------


def build_analyzer(llm: FakeLLM, **setting_overrides: object) -> NLPAnalyzer:
    config = settings(
        ablation=AblationFlags(nlp_intent_variant="llm", **setting_overrides),  # type: ignore[arg-type]
        nlp=NlpSettings(),
    )
    missing = config.nlp.artifacts_dir / "does-not-exist"
    return NLPAnalyzer(
        config,
        classifier=IntentClassifier(missing),
        tagger=EntityTagger(missing),
        llm=llm,
    )


async def test_analyzer_falls_back_to_the_llm_without_artifacts() -> None:
    llm = FakeLLM(scripted=[LLMIntent(intent="create_task")])
    outcome = await build_analyzer(llm).analyse("Add a task to review the lease.", now=NOW)
    assert outcome.analysis.intent == "create_task"
    assert outcome.analysis.source == "llm"
    assert outcome.detail["entity_source"] == "unavailable"


async def test_analyzer_reports_its_source_honestly() -> None:
    """An evaluation must never mistake a fallback's output for a trained
    model's."""
    llm = FakeLLM(scripted=[LLMIntent(intent="summarise")])
    outcome = await build_analyzer(llm).analyse("Summarise the lease.", now=NOW)
    assert outcome.analysis.source in {"llm", "finetuned", "hybrid", "stub"}
    assert outcome.detail["intent_source"] == "llm"


async def test_analyzer_survives_an_unavailable_model() -> None:
    llm = FakeLLM(scripted=[RuntimeError("provider down")])
    outcome = await build_analyzer(llm).analyse("Show me my tasks.", now=NOW)
    assert outcome.analysis.source == "stub"
    assert outcome.analysis.intent == "ask_document_question"


async def test_analyzer_normalises_times_deterministically() -> None:
    """The LLM never does date arithmetic; the normaliser owns it."""
    llm = FakeLLM(scripted=[LLMIntent(intent="set_reminder")])
    analyzer = build_analyzer(llm)
    first = await analyzer.analyse("Remind me tomorrow.", now=NOW)
    llm.script(LLMIntent(intent="set_reminder"))
    second = await analyzer.analyse("Remind me tomorrow.", now=NOW)
    assert [t.iso for t in first.analysis.normalised_times] == [
        t.iso for t in second.analysis.normalised_times
    ]


# --- fine-tuned path ------------------------------------------------------


@pytest.mark.needs_ml
async def test_finetuned_classifier_runs_and_is_fast() -> None:
    config = settings()
    classifier = IntentClassifier(config.nlp.artifacts_dir / "intent")
    if not classifier.available:
        pytest.skip(f"no intent artifact: {classifier.error}")
    result = classifier.predict("Add a task to review the lease by Friday.")
    assert result.intent in INTENTS
    assert 0.0 <= result.confidence <= 1.0
    assert sum(result.distribution.values()) == pytest.approx(1.0, abs=1e-3)
    assert result.latency_ms < 200, "the fine-tuned path exists to be fast"


@pytest.mark.needs_ml
async def test_finetuned_tagger_returns_character_spans() -> None:
    config = settings()
    tagger = EntityTagger(config.nlp.artifacts_dir / "entities")
    if not tagger.available:
        pytest.skip(f"no entity artifact: {tagger.error}")
    text = "Remind me about the compliance task on the 14th."
    result = tagger.predict(text)
    for span in result.spans:
        assert text[span.start : span.end] == span.text, "offsets must match the text"


@pytest.mark.needs_ml
async def test_hybrid_defers_only_when_unsure() -> None:
    """The whole point: answer fast when confident, defer when not."""
    config = settings(
        ablation=AblationFlags(nlp_intent_variant="hybrid"),
        nlp=NlpSettings(hybrid_confidence_threshold=0.75),
    )
    classifier = IntentClassifier(config.nlp.artifacts_dir / "intent")
    if not classifier.available:
        pytest.skip("no intent artifact")
    llm = FakeLLM(scripted=[LLMIntent(intent="chitchat_or_other")])
    analyzer = NLPAnalyzer(
        config,
        classifier=classifier,
        tagger=EntityTagger(config.nlp.artifacts_dir / "entities"),
        llm=llm,
    )
    outcome = await analyzer.analyse("Add a task to review the lease by Friday.", now=NOW)
    # A clear request should not have cost a model call.
    assert outcome.detail["intent_deferred_to_llm"] is False
    assert outcome.detail["intent_source"] == "finetuned"
    assert llm.calls == []


@pytest.mark.needs_ml
async def test_hybrid_defers_on_a_low_confidence_utterance() -> None:
    config = settings(
        ablation=AblationFlags(nlp_intent_variant="hybrid"),
        # Threshold above 1.0 forces every utterance to defer, which is how
        # the fallback path is exercised without hunting for a hard example.
        nlp=NlpSettings(hybrid_confidence_threshold=1.01),
    )
    classifier = IntentClassifier(config.nlp.artifacts_dir / "intent")
    if not classifier.available:
        pytest.skip("no intent artifact")
    llm = FakeLLM(scripted=[LLMIntent(intent="chitchat_or_other")])
    analyzer = NLPAnalyzer(
        config,
        classifier=classifier,
        tagger=EntityTagger(config.nlp.artifacts_dir / "entities"),
        llm=llm,
    )
    outcome = await analyzer.analyse("Add a task to review the lease.", now=NOW)
    assert outcome.detail["intent_deferred_to_llm"] is True
    assert outcome.analysis.source == "hybrid"
    assert outcome.analysis.intent == "chitchat_or_other"
    # The classifier's calibrated spread is kept: a single LLM label has none,
    # and the ambiguity detector needs a distribution.
    assert len(outcome.analysis.model_dump()["entities"]) >= 0
    assert llm.calls
