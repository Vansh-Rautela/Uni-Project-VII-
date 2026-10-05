"""Regex and gazetteer baseline for entity extraction.

Lifecycle role: the entity floor.

Its gazetteers are built from the **training** vocabulary only. The test split
draws open-class entity values that never appear in training, so this baseline
faces the same unseen-entity problem a deployed system faces: it can still
recognise closed classes (priority, status, pronouns) by lookup, but it cannot
recognise a document or task title it has never been given.

That is deliberate. Built from the full vocabulary instead, this baseline
scores F1 0.97 -- entity extraction on this data would be a solved dictionary
problem and a trained tagger would have nothing to demonstrate.
"""

from __future__ import annotations

import re

from nlp.data.fillers import DATE_BARE, split_vocabulary
from nlp.schema import Span

DEFAULT_SEED = 20251005

#: Training vocabulary only -- never the held-out test values.
_TRAIN_POOL, _ = split_vocabulary(DEFAULT_SEED)

GAZETTEERS: list[tuple[str, tuple[str, ...]]] = [
    ("DOCUMENT_REF", _TRAIN_POOL["DOCUMENT_REF"]),
    ("TASK_REF", _TRAIN_POOL["TASK_REF"]),
    ("TASK_TITLE", _TRAIN_POOL["TASK_TITLE"]),
    ("DATE_TIME_EXPR", _TRAIN_POOL["DATE_TIME_EXPR"] + DATE_BARE),
    ("PRIORITY", _TRAIN_POOL["PRIORITY"]),
    ("STATUS", _TRAIN_POOL["STATUS"]),
    ("PERSON", _TRAIN_POOL["PERSON"]),
    ("REFERENCE_PRONOUN", _TRAIN_POOL["REFERENCE_PRONOUN"]),
]

#: Patterns for forms no gazetteer can enumerate.
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("DOCUMENT_REF", re.compile(r"\b[\w-]+\.(pdf|docx|md|txt)\b", re.I)),
    ("DATE_TIME_EXPR", re.compile(r"\b\d{1,2}:\d{2}\s?(am|pm)?\b", re.I)),
    ("DATE_TIME_EXPR", re.compile(r"\b\d{1,2}(st|nd|rd|th)\b", re.I)),
]

_ENTRIES: list[tuple[str, str]] = sorted(
    [(label, value) for label, values in GAZETTEERS for value in values],
    key=lambda pair: -len(pair[1]),
)


def predict(text: str) -> list[Span]:
    lowered = text.lower()
    taken: list[tuple[int, int]] = []
    spans: list[Span] = []

    def free(start: int, end: int) -> bool:
        return not any(start < e and s < end for s, e in taken)

    for label, value in _ENTRIES:
        needle = value.lower()
        start = 0
        while (index := lowered.find(needle, start)) != -1:
            end = index + len(needle)
            before_ok = index == 0 or not lowered[index - 1].isalnum()
            after_ok = end == len(lowered) or not lowered[end].isalnum()
            if before_ok and after_ok and free(index, end):
                spans.append(Span(label=label, start=index, end=end, text=text[index:end]))
                taken.append((index, end))
            start = end

    for label, pattern in PATTERNS:
        for match in pattern.finditer(text):
            if free(match.start(), match.end()):
                spans.append(
                    Span(label=label, start=match.start(), end=match.end(), text=match.group())
                )
                taken.append((match.start(), match.end()))

    return sorted(spans, key=lambda s: s.start)


def predict_many(texts: list[str]) -> list[list[Span]]:
    return [predict(t) for t in texts]
