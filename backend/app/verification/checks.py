"""Deterministic verification checks (Section 9).

Lifecycle role: stage 8. Everything here is ordinary code. No language model
is asked whether the system did what it said it did, because a model that
drafted a claim is the worst available witness to it.

Three checks, in increasing order of how much they can prove:

* **Action read-back.** Re-read every row a state-changing tool claims to have
  written and compare it field by field with what was claimed. This is the
  strongest check in the system: it compares an assertion against the database.
* **Citation validity.** Every cited chunk must be one retrieval actually
  returned for this request. A citation to anything else was invented.
* **Claim support.** Each sentence of an answer must share enough content with
  the passages cited to be plausibly drawn from them. This is a *lexical*
  check and is deliberately weak -- see :func:`check_claims`.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Any

from app.agents.contracts import ClaimVerdict, VerificationReport

#: Words carrying no evidentiary weight; sharing them proves nothing.
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
        "you",
        "your",
        "not",
        "no",
        "do",
        "does",
        "did",
        "this",
        "these",
        "those",
        "there",
        "their",
        "they",
        "them",
        "he",
        "she",
        "his",
        "her",
        "we",
        "us",
        "our",
        "but",
        "if",
        "then",
        "than",
        "so",
        "can",
        "could",
        "should",
        "would",
        "may",
        "might",
        "must",
        "about",
        "into",
        "over",
        "under",
        "after",
        "before",
    ]
)

#: Fields a read-back compares. Others (timestamps the database sets) are not
#: claimed by the tool, so a difference there is not a discrepancy.
TASK_FIELDS = ("title", "status", "priority", "notes")


@dataclass(frozen=True)
class ActionCheck:
    tool: str
    row_id: str
    ok: bool
    detail: str

    def render(self) -> str:
        mark = "ok" if self.ok else VerificationReport.MISMATCH
        return f"{self.tool} {self.row_id}: {mark} -- {self.detail}"


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9'-]*", text.lower()) if w not in STOPWORDS}


def split_claims(answer: str) -> list[str]:
    """Sentence-ish split. A claim the user could check separately."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", answer.strip())
    return [p.strip() for p in parts if len(p.strip()) > 12]


async def read_back_actions(
    tool_results: list[Any],
    *,
    tasks: Any,
    reminders: Any,
    user_id: uuid.UUID,
) -> list[ActionCheck]:
    """Confirm every claimed state change is actually in the database.

    A tool result saying ``ok`` is the executor's account of what it did. This
    goes back to the rows and checks.
    """
    checks: list[ActionCheck] = []
    for result in tool_results:
        if not (result.ok and result.output):
            continue
        if result.tool in ("create_task", "update_task"):
            claimed = result.output
            raw_id = claimed.get("task_id")
            if not raw_id:
                checks.append(ActionCheck(result.tool, "?", False, "no task id was returned"))
                continue
            row = await tasks.get(user_id, uuid.UUID(str(raw_id)))
            if row is None:
                checks.append(
                    ActionCheck(result.tool, str(raw_id), False, "no such row belongs to the user")
                )
                continue
            differences = [
                f"{field}: claimed {claimed.get(field)!r}, stored {getattr(row, field)!r}"
                for field in TASK_FIELDS
                if field in claimed and claimed.get(field) != getattr(row, field)
            ]
            checks.append(
                ActionCheck(
                    result.tool,
                    str(raw_id),
                    not differences,
                    "; ".join(differences) if differences else "row matches what was claimed",
                )
            )
        elif result.tool == "set_reminder":
            claimed = result.output
            task_id = claimed.get("task_id")
            reminder_id = str(claimed.get("reminder_id", "?"))
            if not task_id:
                checks.append(
                    ActionCheck(result.tool, reminder_id, False, "no task id was returned")
                )
                continue
            rows = await reminders.for_task(user_id, uuid.UUID(str(task_id)))
            found = any(str(r.id) == reminder_id for r in rows)
            checks.append(
                ActionCheck(
                    result.tool,
                    reminder_id,
                    found,
                    "reminder is attached to the task"
                    if found
                    else "no reminder with that id is attached to the task",
                )
            )
    return checks


def check_citations(citations: list[Any], retrieved_chunk_ids: set[str]) -> tuple[bool, list[str]]:
    """Every citation must point at a chunk retrieval returned this request."""
    problems = [
        f"cited chunk {c.chunk_id} was not retrieved for this request"
        for c in citations
        if str(c.chunk_id) not in retrieved_chunk_ids
    ]
    return (not problems), problems


def check_claims(
    answer: str, passages: list[dict[str, Any]], *, min_overlap: float = 0.35
) -> list[ClaimVerdict]:
    """Lexical support for each claim in an answer.

    This is the weakest of the three checks and is honest about it. Sharing
    content words with a passage is evidence that a sentence was *drawn from*
    it, not proof that the passage *entails* it: a claim that reverses the
    passage's meaning ("the report is not due on the 14th") shares nearly every
    word with it. The check therefore catches invention -- a sentence with no
    basis in the retrieved text -- and does not claim to catch contradiction.
    Settling entailment needs an NLI model, which Section 12 lists as the
    extension this check is designed to be replaced by.
    """
    if not passages:
        return []
    verdicts: list[ClaimVerdict] = []
    for claim in split_claims(answer):
        wanted = content_words(claim)
        if not wanted:
            continue
        best_score = 0.0
        supporting: list[uuid.UUID] = []
        for passage in passages:
            have = content_words(str(passage.get("text", "")))
            score = len(wanted & have) / len(wanted)
            if score >= min_overlap:
                supporting.append(uuid.UUID(str(passage["chunk_id"])))
            best_score = max(best_score, score)
        verdicts.append(
            ClaimVerdict(
                claim=claim,
                supported=bool(supporting),
                supporting_chunk_ids=supporting,
                note=None
                if supporting
                else f"no cited passage shares enough content (best {best_score:.2f})",
            )
        )
    return verdicts


__all__ = [
    "ActionCheck",
    "check_citations",
    "check_claims",
    "content_words",
    "read_back_actions",
    "split_claims",
]
