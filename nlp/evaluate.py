"""Metrics for the NLP layer.

Lifecycle role: the single implementation every baseline and every trained
model is scored by, so a comparison table compares models rather than
measurement code.

Entity scoring is **span-level exact match**: a prediction counts only if its
label, start and end all match a gold span. This is computed directly from
character spans rather than via BIO tags, because a tokenizer mismatch between
two systems would otherwise show up as a difference in accuracy. BIO
conversion exists separately for the Phase 3 token classifier, which needs it
as input.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from nlp.schema import ENTITIES, INTENTS, Example, Span


@dataclass
class ClassScore:
    label: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass
class IntentMetrics:
    accuracy: float
    macro_f1: float
    weighted_f1: float
    per_class: list[ClassScore]
    confusion: dict[str, dict[str, int]]
    n: int

    def to_json(self) -> dict[str, Any]:
        return {
            "accuracy": round(self.accuracy, 4),
            "macro_f1": round(self.macro_f1, 4),
            "weighted_f1": round(self.weighted_f1, 4),
            "n": self.n,
            "per_class": [
                {
                    "label": c.label,
                    "precision": round(c.precision, 4),
                    "recall": round(c.recall, 4),
                    "f1": round(c.f1, 4),
                    "support": c.support,
                }
                for c in self.per_class
            ],
            "confusion": self.confusion,
        }


@dataclass
class EntityMetrics:
    precision: float
    recall: float
    f1: float
    per_label: list[ClassScore]
    gold_total: int
    predicted_total: int
    matched: int
    #: Predicted the right characters, wrong label.
    label_confusions: dict[str, int] = field(default_factory=dict)
    #: Right label, overlapping but not identical characters.
    boundary_errors: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "gold_total": self.gold_total,
            "predicted_total": self.predicted_total,
            "matched": self.matched,
            "boundary_errors": self.boundary_errors,
            "label_confusions": self.label_confusions,
            "per_label": [
                {
                    "label": c.label,
                    "precision": round(c.precision, 4),
                    "recall": round(c.recall, 4),
                    "f1": round(c.f1, 4),
                    "support": c.support,
                }
                for c in self.per_label
            ],
        }


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def intent_metrics(gold: list[str], predicted: list[str]) -> IntentMetrics:
    if len(gold) != len(predicted):
        raise ValueError("gold and predicted must be the same length")
    n = len(gold)
    correct = sum(1 for g, p in zip(gold, predicted, strict=True) if g == p)

    confusion: dict[str, dict[str, int]] = {g: dict.fromkeys(INTENTS, 0) for g in INTENTS}
    for g, p in zip(gold, predicted, strict=True):
        confusion.setdefault(g, dict.fromkeys(INTENTS, 0))
        confusion[g][p] = confusion[g].get(p, 0) + 1

    per_class: list[ClassScore] = []
    for label in INTENTS:
        tp = sum(1 for g, p in zip(gold, predicted, strict=True) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, predicted, strict=True) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, predicted, strict=True) if g == label and p != label)
        precision, recall, f1 = _prf(tp, fp, fn)
        per_class.append(ClassScore(label, precision, recall, f1, tp + fn))

    present = [c for c in per_class if c.support > 0]
    macro_f1 = sum(c.f1 for c in present) / len(present) if present else 0.0
    total_support = sum(c.support for c in present) or 1
    weighted_f1 = sum(c.f1 * c.support for c in present) / total_support

    return IntentMetrics(
        accuracy=correct / n if n else 0.0,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        per_class=per_class,
        confusion=confusion,
        n=n,
    )


def _key(span: Span) -> tuple[str, int, int]:
    return (span.label, span.start, span.end)


def entity_metrics(gold: list[list[Span]], predicted: list[list[Span]]) -> EntityMetrics:
    """Span-level exact match, with the two near-miss modes counted separately.

    Reporting *why* a prediction missed -- wrong label on the right characters,
    or right label on the wrong boundary -- is what makes the error analysis
    actionable; a single F1 cannot distinguish them.
    """
    tp_by_label = Counter[str]()
    fp_by_label = Counter[str]()
    fn_by_label = Counter[str]()
    label_confusions = Counter[str]()
    boundary_errors = 0
    gold_total = predicted_total = matched = 0

    for gold_spans, predicted_spans in zip(gold, predicted, strict=True):
        gold_keys = {_key(s): s for s in gold_spans}
        predicted_keys = {_key(s): s for s in predicted_spans}
        gold_total += len(gold_keys)
        predicted_total += len(predicted_keys)

        for key, span in predicted_keys.items():
            if key in gold_keys:
                tp_by_label[span.label] += 1
                matched += 1
                continue
            fp_by_label[span.label] += 1
            same_chars = next(
                (g for g in gold_spans if g.start == span.start and g.end == span.end), None
            )
            if same_chars is not None:
                label_confusions[f"{same_chars.label}->{span.label}"] += 1
            elif any(
                g.label == span.label and g.start < span.end and span.start < g.end
                for g in gold_spans
            ):
                boundary_errors += 1

        for key, span in gold_keys.items():
            if key not in predicted_keys:
                fn_by_label[span.label] += 1

    per_label: list[ClassScore] = []
    for label in ENTITIES:
        precision, recall, f1 = _prf(tp_by_label[label], fp_by_label[label], fn_by_label[label])
        per_label.append(
            ClassScore(label, precision, recall, f1, tp_by_label[label] + fn_by_label[label])
        )

    precision, recall, f1 = _prf(
        sum(tp_by_label.values()), sum(fp_by_label.values()), sum(fn_by_label.values())
    )
    return EntityMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        per_label=per_label,
        gold_total=gold_total,
        predicted_total=predicted_total,
        matched=matched,
        label_confusions=dict(label_confusions.most_common(10)),
        boundary_errors=boundary_errors,
    )


def to_bio(example: Example, tokens: list[tuple[str, int, int]]) -> list[str]:
    """Character spans -> BIO tags over supplied (token, start, end) triples.

    Used by the Phase 3 token classifier, which needs BIO input. Not used for
    scoring: scoring is span-level so it cannot be perturbed by tokenisation.
    """
    tags = ["O"] * len(tokens)
    for span in example.spans:
        first = True
        for i, (_, start, end) in enumerate(tokens):
            if start >= span.start and end <= span.end:
                tags[i] = ("B-" if first else "I-") + span.label
                first = False
    return tags


def confusion_table(metrics: IntentMetrics, top: int = 8) -> list[tuple[str, str, int]]:
    """The most frequent (gold, predicted, count) mistakes."""
    rows = [
        (gold, predicted, count)
        for gold, row in metrics.confusion.items()
        for predicted, count in row.items()
        if gold != predicted and count > 0
    ]
    return sorted(rows, key=lambda r: -r[2])[:top]


def render_confusion(metrics: IntentMetrics) -> str:
    """A compact square confusion matrix, rows = gold, columns = predicted."""
    labels = [label for label in INTENTS if any(metrics.confusion.get(label, {}).values())]
    width = max((len(label) for label in labels), default=10)
    header = " " * (width + 2) + " ".join(f"{label[:6]:>6}" for label in labels)
    lines = [header]
    for gold in labels:
        row = metrics.confusion.get(gold, {})
        cells = " ".join(f"{row.get(p, 0):>6}" if row.get(p, 0) else f"{'·':>6}" for p in labels)
        lines.append(f"{gold:<{width}}  {cells}")
    return "\n".join(lines)
