"""LLM few-shot baseline for entity extraction.

Lifecycle role: the "just ask the model" comparison for spans.

**It is asked for entity *text*, not offsets.** Models are unreliable at
counting characters, and scoring an offset the model guessed would measure
arithmetic rather than extraction. The predicted text is located in the
utterance afterwards, which is the standard way to make this comparable with
a span-based system. A predicted string that does not occur in the utterance
is dropped and counted -- a hallucinated entity should cost recall, not
silently vanish.
"""

from __future__ import annotations

import asyncio
import random
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.llm.base import BaseLLMClient, Message
from nlp.schema import ENTITIES, Example, Span

EntityLabel = Literal[
    "DOCUMENT_REF",
    "TASK_REF",
    "TASK_TITLE",
    "DATE_TIME_EXPR",
    "PRIORITY",
    "STATUS",
    "PERSON",
    "REFERENCE_PRONOUN",
]


class PredictedEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: EntityLabel
    text: str


class EntityPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entities: list[PredictedEntity] = Field(default_factory=list)


SYSTEM = """You tag entities in a single user request to a document-and-task \
assistant.

DOCUMENT_REF       a document the user refers to ("the lease", "q3-report.pdf")
TASK_REF           a reference to an EXISTING task ("the compliance task")
TASK_TITLE         the title of a NEW task being created ("review the lease")
DATE_TIME_EXPR     any time expression, including its preposition ("by the 14th")
PRIORITY           "high priority", "urgent", "low priority"
STATUS             "done", "open", "overdue", "in progress"
PERSON             a named person or role ("Priya", "the landlord")
REFERENCE_PRONOUN  "it", "that", "this", "the previous one", "the same"

Copy each entity's text EXACTLY as it appears in the request -- same words, \
same casing, no additions. Return an empty list if there are none.

TASK_REF and TASK_TITLE are different: a reference to a task that already \
exists is not the title of a new one.

{examples}"""


def build_examples(train_set: list[Example], count: int, seed: int) -> str:
    rng = random.Random(seed)
    with_spans = [e for e in train_set if e.spans]
    by_label: dict[str, list[Example]] = {}
    for example in with_spans:
        for span in example.spans:
            by_label.setdefault(span.label, []).append(example)

    chosen: list[Example] = []
    seen: set[str] = set()
    # Cover every label at least once before filling the rest at random.
    for label in ENTITIES:
        for example in by_label.get(label, [])[:1]:
            if example.id not in seen:
                chosen.append(example)
                seen.add(example.id)
    remaining = [e for e in with_spans if e.id not in seen]
    chosen.extend(rng.sample(remaining, min(count, len(remaining))))

    lines = ["Examples:"]
    for example in chosen:
        tagged = ", ".join(f"{s.label}={s.text!r}" for s in example.spans)
        lines.append(f"  {example.text}  ->  [{tagged}]")
    return "\n".join(lines)


def locate(text: str, predicted: list[PredictedEntity]) -> tuple[list[Span], int]:
    """Turn predicted texts into spans. Returns (spans, dropped_count)."""
    spans: list[Span] = []
    taken: list[tuple[int, int]] = []
    dropped = 0
    for entity in predicted:
        needle = entity.text.strip()
        if not needle:
            dropped += 1
            continue
        index = text.find(needle)
        if index == -1:
            index = text.lower().find(needle.lower())
        if index == -1:
            dropped += 1  # hallucinated: not present in the utterance
            continue
        start, end = index, index + len(needle)
        if any(start < e and s < end for s, e in taken):
            dropped += 1
            continue
        taken.append((start, end))
        spans.append(Span(label=entity.label, start=start, end=end, text=text[start:end]))
    return sorted(spans, key=lambda s: s.start), dropped


async def predict_many(
    client: BaseLLMClient,
    texts: list[str],
    train_set: list[Example],
    *,
    shots: int = 10,
    concurrency: int = 4,
    seed: int = 20251005,
) -> tuple[list[list[Span]], dict[str, int]]:
    system = SYSTEM.format(examples=build_examples(train_set, shots, seed))
    semaphore = asyncio.Semaphore(concurrency)
    stats: dict[str, int] = {
        "failures": 0,
        "repairs": 0,
        "dropped": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    }

    async def one(text: str) -> list[Span]:
        async with semaphore:
            try:
                result = await client.complete_structured(
                    schema=EntityPrediction,
                    system=system,
                    messages=[Message(role="user", content=text)],
                    max_tokens=400,
                )
            except Exception:
                stats["failures"] += 1
                return []
            stats["repairs"] += result.completion.repair_attempts
            stats["input_tokens"] += result.completion.usage.input_tokens
            stats["output_tokens"] += result.completion.usage.output_tokens
            spans, dropped = locate(text, result.value.entities)
            stats["dropped"] += dropped
            return spans

    predictions = await asyncio.gather(*(one(t) for t in texts))
    return list(predictions), stats
