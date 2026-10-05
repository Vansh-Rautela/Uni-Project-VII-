"""Re-export the label vocabulary so runtime code does not import `nlp/`.

Lifecycle role: keeps the research package (`nlp/`, with its training scripts
and torch dependency) off the API's import path, while guaranteeing both use
the same labels -- the definitions live in `nlp/schema.py` and are mirrored
here only as names.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Entity(StrEnum):
    DOCUMENT_REF = "DOCUMENT_REF"
    TASK_REF = "TASK_REF"
    TASK_TITLE = "TASK_TITLE"
    DATE_TIME_EXPR = "DATE_TIME_EXPR"
    PRIORITY = "PRIORITY"
    STATUS = "STATUS"
    PERSON = "PERSON"
    REFERENCE_PRONOUN = "REFERENCE_PRONOUN"


ENTITIES: tuple[str, ...] = tuple(e.value for e in Entity)
BIO_TAGS: tuple[str, ...] = ("O", *[f"{p}-{e}" for e in ENTITIES for p in ("B", "I")])


@dataclass(frozen=True)
class Span:
    label: str
    start: int
    end: int
    text: str
