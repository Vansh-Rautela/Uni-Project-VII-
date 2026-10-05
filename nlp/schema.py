"""The labelled schema: ten intents and eight entity tags.

Lifecycle role: the single definition of what the NLP layer predicts. The
runtime contracts in ``backend/app/agents/contracts.py`` import the same
vocabulary, so a label that exists in the dataset but not in the system (or
the reverse) is a type error rather than a silent mismatch.

**Ten intents, single-label.** Each maps 1:1 onto an agent and a tool, so
intent accuracy directly predicts routing accuracy. Two classes the original
proposal listed are deliberately absent: ``multi_step_request`` is a
*structural* property (it becomes ``is_multi_step`` + ``sub_intents``, because
"find the deadline and create a task" is both ``extract_information`` and
``create_task`` and a flat label makes it unannotatable), and
``needs_clarification`` is a property of an utterance *in context* that the
ambiguity detector already measures (docs/DECISIONS.md #20).

**Eight BIO entity tags.** ``TASK_REF`` is an addition to the original
proposal: ``update_task`` and ``set_reminder`` both need a ``task_id`` slot,
and without a span for it the two most failure-prone tools have no measurable
slot filling. A reference *to* an existing task is not a title *for* a new one
(docs/DECISIONS.md #21).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from enum import StrEnum


class Intent(StrEnum):
    ASK_DOCUMENT_QUESTION = "ask_document_question"
    EXTRACT_INFORMATION = "extract_information"
    SUMMARISE = "summarise"
    COMPARE_DOCUMENTS = "compare_documents"
    CREATE_TASK = "create_task"
    UPDATE_TASK = "update_task"
    LIST_TASKS = "list_tasks"
    SET_REMINDER = "set_reminder"
    ANALYSE_TASKS = "analyse_tasks"
    CHITCHAT_OR_OTHER = "chitchat_or_other"


INTENTS: tuple[str, ...] = tuple(i.value for i in Intent)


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

#: BIO tag set used by the token classifier and by seqeval.
BIO_TAGS: tuple[str, ...] = ("O", *[f"{p}-{e}" for e in ENTITIES for p in ("B", "I")])

#: Intent -> the agent that handles it. ``None`` means no agent is needed.
INTENT_TO_AGENT: dict[Intent, str | None] = {
    Intent.ASK_DOCUMENT_QUESTION: "knowledge",
    Intent.EXTRACT_INFORMATION: "knowledge",
    Intent.SUMMARISE: "analysis",
    Intent.COMPARE_DOCUMENTS: "analysis",
    Intent.CREATE_TASK: "task",
    Intent.UPDATE_TASK: "task",
    Intent.LIST_TASKS: "task",
    Intent.SET_REMINDER: "task",
    Intent.ANALYSE_TASKS: "analysis",
    Intent.CHITCHAT_OR_OTHER: None,
}

#: Slots an intent needs before it can be acted on. Missing slots are one of
#: the three ambiguity signals (the others are classifier entropy and
#: unresolved references).
REQUIRED_SLOTS: dict[Intent, tuple[str, ...]] = {
    Intent.ASK_DOCUMENT_QUESTION: (),
    Intent.EXTRACT_INFORMATION: (),
    Intent.SUMMARISE: (),
    Intent.COMPARE_DOCUMENTS: (Entity.DOCUMENT_REF.value,),
    Intent.CREATE_TASK: (Entity.TASK_TITLE.value,),
    Intent.UPDATE_TASK: (Entity.TASK_REF.value,),
    Intent.LIST_TASKS: (),
    Intent.SET_REMINDER: (Entity.TASK_REF.value, Entity.DATE_TIME_EXPR.value),
    Intent.ANALYSE_TASKS: (),
    Intent.CHITCHAT_OR_OTHER: (),
}


@dataclass(frozen=True)
class Span:
    """A labelled character span. ``text`` is redundant with the offsets but
    makes a mislabelled example obvious when reading the JSONL by eye."""

    label: str
    start: int
    end: int
    text: str

    def validate(self, utterance: str) -> None:
        actual = utterance[self.start : self.end]
        if actual != self.text:
            raise ValueError(
                f"span {self.label} claims {self.text!r} at [{self.start}:{self.end}] "
                f"but the text there is {actual!r}"
            )
        if self.label not in ENTITIES:
            raise ValueError(f"unknown entity label {self.label!r}")


@dataclass
class Example:
    id: str
    text: str
    intent: str
    spans: list[Span]
    #: How this example came to exist. Reported in the dataset card and used
    #: to report metrics separately by provenance.
    source: str = "template"
    style: str = "neutral"
    is_multi_step: bool = False
    sub_intents: tuple[str, ...] = ()
    hand_reviewed: bool = False
    review_note: str | None = None

    def validate(self) -> None:
        if self.intent not in INTENTS:
            raise ValueError(f"unknown intent {self.intent!r} in {self.id}")
        for span in self.spans:
            span.validate(self.text)
        ordered = sorted(self.spans, key=lambda s: s.start)
        for a, b in itertools.pairwise(ordered):
            if b.start < a.end:
                raise ValueError(f"overlapping spans in {self.id}: {a} and {b}")

    def to_json(self) -> dict[str, object]:
        return {
            "id": self.id,
            "text": self.text,
            "intent": self.intent,
            "spans": [
                {"label": s.label, "start": s.start, "end": s.end, "text": s.text}
                for s in self.spans
            ],
            "source": self.source,
            "style": self.style,
            "is_multi_step": self.is_multi_step,
            "sub_intents": list(self.sub_intents),
            "hand_reviewed": self.hand_reviewed,
            "review_note": self.review_note,
        }

    @classmethod
    def from_json(cls, data: dict) -> Example:
        return cls(
            id=data["id"],
            text=data["text"],
            intent=data["intent"],
            spans=[Span(**s) for s in data["spans"]],
            source=data.get("source", "template"),
            style=data.get("style", "neutral"),
            is_multi_step=data.get("is_multi_step", False),
            sub_intents=tuple(data.get("sub_intents", ())),
            hand_reviewed=data.get("hand_reviewed", False),
            review_note=data.get("review_note"),
        )
