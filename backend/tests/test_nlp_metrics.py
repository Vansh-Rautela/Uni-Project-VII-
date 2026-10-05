"""The metrics module. If scoring is wrong, every comparison is wrong."""

from __future__ import annotations

import pytest
from nlp.evaluate import entity_metrics, intent_metrics, to_bio
from nlp.schema import Example, Span


def test_perfect_intent_prediction() -> None:
    gold = ["create_task", "list_tasks", "create_task"]
    m = intent_metrics(gold, list(gold))
    assert m.accuracy == 1.0
    assert m.macro_f1 == 1.0


def test_intent_macro_f1_ignores_absent_classes() -> None:
    """Macro-F1 over ten classes when only two appear would be wrong by a
    factor of five."""
    gold = ["create_task", "create_task", "list_tasks", "list_tasks"]
    predicted = ["create_task", "create_task", "list_tasks", "list_tasks"]
    assert intent_metrics(gold, predicted).macro_f1 == 1.0


def test_intent_per_class_support_counts_gold_not_predictions() -> None:
    gold = ["create_task", "create_task", "list_tasks"]
    predicted = ["create_task", "list_tasks", "list_tasks"]
    m = intent_metrics(gold, predicted)
    by_label = {c.label: c for c in m.per_class}
    assert by_label["create_task"].support == 2
    assert by_label["list_tasks"].support == 1
    assert by_label["create_task"].recall == pytest.approx(0.5)
    assert by_label["list_tasks"].precision == pytest.approx(0.5)


def test_confusion_records_the_mistake() -> None:
    m = intent_metrics(["create_task"], ["set_reminder"])
    assert m.confusion["create_task"]["set_reminder"] == 1
    assert m.confusion["create_task"]["create_task"] == 0


def test_mismatched_lengths_are_rejected() -> None:
    with pytest.raises(ValueError, match="same length"):
        intent_metrics(["a"], ["a", "b"])


# --- entities -------------------------------------------------------------


def _span(label: str, start: int, end: int, text: str) -> Span:
    return Span(label=label, start=start, end=end, text=text)


def test_exact_span_match_scores_one() -> None:
    gold = [[_span("DOCUMENT_REF", 0, 9, "the lease")]]
    m = entity_metrics(gold, [list(gold[0])])
    assert m.f1 == 1.0
    assert m.matched == 1


def test_right_characters_wrong_label_is_counted_as_a_confusion() -> None:
    """Reporting *why* a prediction missed is what makes the error analysis
    actionable; a single F1 cannot distinguish the two near-miss modes."""
    gold = [[_span("TASK_REF", 0, 9, "the lease")]]
    predicted = [[_span("DOCUMENT_REF", 0, 9, "the lease")]]
    m = entity_metrics(gold, predicted)
    assert m.f1 == 0.0
    assert m.label_confusions == {"TASK_REF->DOCUMENT_REF": 1}
    assert m.boundary_errors == 0


def test_right_label_wrong_boundary_is_counted_separately() -> None:
    gold = [[_span("DOCUMENT_REF", 0, 9, "the lease")]]
    predicted = [[_span("DOCUMENT_REF", 4, 9, "lease")]]
    m = entity_metrics(gold, predicted)
    assert m.f1 == 0.0
    assert m.boundary_errors == 1
    assert m.label_confusions == {}


def test_missing_prediction_costs_recall_not_precision() -> None:
    gold = [[_span("DOCUMENT_REF", 0, 9, "the lease")]]
    m = entity_metrics(gold, [[]])
    assert m.recall == 0.0
    assert m.precision == 0.0  # nothing predicted at all
    assert m.gold_total == 1
    assert m.predicted_total == 0


def test_spurious_prediction_costs_precision() -> None:
    m = entity_metrics([[]], [[_span("PERSON", 0, 5, "Priya")]])
    assert m.precision == 0.0
    assert m.predicted_total == 1
    assert m.gold_total == 0


def test_per_label_support_is_gold_count() -> None:
    gold = [[_span("PERSON", 0, 5, "Priya"), _span("STATUS", 9, 13, "done")]]
    predicted = [[_span("PERSON", 0, 5, "Priya")]]
    m = entity_metrics(gold, predicted)
    by_label = {c.label: c for c in m.per_label}
    assert by_label["PERSON"].f1 == 1.0
    assert by_label["STATUS"].support == 1
    assert by_label["STATUS"].recall == 0.0


# --- BIO conversion -------------------------------------------------------


def test_bio_conversion_marks_begin_and_inside() -> None:
    text = "Summarise the lease now"
    example = Example(
        id="x",
        text=text,
        intent="summarise",
        spans=[_span("DOCUMENT_REF", 10, 19, "the lease")],
    )
    tokens = [(w, text.index(w), text.index(w) + len(w)) for w in text.split()]
    assert to_bio(example, tokens) == ["O", "B-DOCUMENT_REF", "I-DOCUMENT_REF", "O"]
