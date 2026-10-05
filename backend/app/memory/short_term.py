"""Short-term memory: the sliding window, the running summary, salient entities.

Lifecycle role: stage 1 of the request lifecycle. It runs *before* NLP
analysis because reference resolution needs the history to resolve "it"
against (docs/DECISIONS.md #26).

Three pieces, each with a different job:

**The window** is the last N turns, verbatim. Cheap and lossless, and it is
what makes an immediate follow-up work.

**The running summary** condenses what has fallen out of the window. Without
it a long conversation silently forgets its own beginning; with it the early
turns survive as a paragraph rather than as nothing. The summariser is its own
prompt and is tested separately.

**Salient entities** are the documents, tasks and titles mentioned recently,
tracked explicitly rather than re-derived from text each turn. Phase 3
recovered them with a regex over recent messages, which worked for "the
compliance report" and failed for anything the pattern did not anticipate.
Tracking them at write time is both cheaper and more accurate.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.core.llm.base import BaseLLMClient, Message
from app.core.logging import get_logger
from app.db.models import Session as SessionRow
from app.nlp.reference import SalientEntity
from app.nlp.schema_bridge import Entity

log = get_logger(__name__)

#: Entity labels worth keeping as antecedents for a later turn. A PRIORITY or
#: a STATUS is never what "it" refers to.
ANTECEDENT_LABELS: tuple[str, ...] = (
    Entity.DOCUMENT_REF.value,
    Entity.TASK_REF.value,
    Entity.TASK_TITLE.value,
    Entity.PERSON.value,
)

#: How many salient entities to carry. Beyond a handful, the most recent ones
#: are what resolution actually uses, and an unbounded list is a slow leak
#: into every prompt.
MAX_SALIENT = 12


class ConversationSummary(BaseModel):
    """Contract for the summarisation step."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(
        description="Third person, under 120 words. What the user asked for and "
        "what was established. Facts only."
    )


SUMMARY_SYSTEM = """You maintain a running summary of a conversation between a \
user and a document-and-task assistant.

Write a single paragraph, third person, under 120 words. Keep: what documents \
the user is working with, what they have asked about, what facts were \
established, and what tasks or reminders were created.

Drop pleasantries and the assistant's phrasing. Do not speculate about what \
the user wants next. If an earlier summary is provided, fold the new turns \
into it rather than appending."""


@dataclass
class ShortTermContext:
    """What the NLP layer and the agents get to see of the conversation."""

    turns: list[dict[str, str]] = field(default_factory=list)
    summary: str | None = None
    salient: list[SalientEntity] = field(default_factory=list)
    summarised_turns: int = 0
    latency_ms: float = 0.0

    def as_messages(self) -> list[Message]:
        messages: list[Message] = []
        if self.summary:
            messages.append(
                Message(
                    role="user",
                    content=f"[Earlier in this conversation: {self.summary}]",
                )
            )
        messages.extend(Message(role=t["role"], content=t["content"]) for t in self.turns)
        return messages


def salient_from_rows(stored: list[dict[str, Any]]) -> list[SalientEntity]:
    return [
        SalientEntity(
            label=row["label"], text=row["text"], turn_index=int(row.get("turn_index", 0))
        )
        for row in stored
    ]


def update_salient(
    existing: list[dict[str, Any]],
    entities: list[Any],
    turn_index: int,
) -> list[dict[str, Any]]:
    """Fold this turn's entities into the salient set, most recent first.

    An entity mentioned again is *refreshed* rather than duplicated: "the
    lease" said three turns apart is one antecedent that is still current, not
    three competing ones.
    """
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for entity in entities:
        label = getattr(entity, "label", None)
        text = (getattr(entity, "text", "") or "").strip()
        if label not in ANTECEDENT_LABELS or not text:
            continue
        key = (label, text.lower())
        if key in seen:
            continue
        seen.add(key)
        merged.append({"label": label, "text": text, "turn_index": turn_index})

    for row in existing:
        key = (row["label"], row["text"].lower())
        if key in seen:
            continue
        seen.add(key)
        merged.append(row)

    return merged[:MAX_SALIENT]


async def summarise(
    client: BaseLLMClient,
    turns: list[dict[str, str]],
    previous: str | None = None,
) -> str | None:
    """Fold turns into a running summary. Returns None if it could not run.

    A failed summarisation returns the previous summary rather than an empty
    one: losing the old summary because the new one failed would be a worse
    outcome than not updating it.
    """
    if not turns:
        return previous
    transcript = "\n".join(f"{t['role']}: {t['content']}" for t in turns)
    prompt = (
        f"Existing summary:\n{previous}\n\nNew turns:\n{transcript}"
        if previous
        else f"Conversation:\n{transcript}"
    )
    try:
        result = await client.complete_structured(
            schema=ConversationSummary,
            system=SUMMARY_SYSTEM,
            messages=[Message(role="user", content=prompt)],
            max_tokens=300,
        )
    except Exception as exc:
        log.warning("summarisation_failed", error=str(exc))
        return previous
    return result.value.summary.strip() or previous


class ShortTermMemory:
    """Assembles the window, the summary and the salient entities."""

    def __init__(self, *, window_turns: int, summarise_after: int) -> None:
        self._window = window_turns
        self._summarise_after = summarise_after

    async def assemble(
        self,
        *,
        session: SessionRow | None,
        history: list[Any],
        current_input: str,
        summariser: BaseLLMClient | None = None,
    ) -> ShortTermContext:
        started = time.perf_counter()

        turns = [
            {"role": message.role, "content": message.content}
            for message in history
            if not (message.role == "user" and message.content == current_input)
        ]
        window = turns[-self._window :]
        overflow = turns[: -self._window] if len(turns) > self._window else []

        summary = session.rolling_summary if session else None
        tracked = (session.salient_entities or {}) if session else {}
        summarised = int(tracked.get("summarised_turns", 0))

        # Only summarise turns that have actually fallen out of the window and
        # have not been folded in already.
        pending = overflow[summarised:]
        if summariser is not None and len(pending) >= self._summarise_after:
            summary = await summarise(summariser, pending, summary)
            summarised += len(pending)

        stored = tracked.get("entities", [])
        return ShortTermContext(
            turns=window,
            summary=summary,
            salient=salient_from_rows(stored),
            summarised_turns=summarised,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
