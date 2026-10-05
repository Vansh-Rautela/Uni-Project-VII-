"""The long-term memory write policy.

Lifecycle role: decides what the system is allowed to remember about a user
between sessions (Section 6, D7).

The policy is deliberately narrow, and the narrowness is the point. Only
information **the user explicitly stated about themselves, their preferences
or their projects** is eligible. Never assistant-generated claims, never
document content, never credentials.

Shape: an LLM proposes candidates, then a **deterministic filter** decides.
The filter is where the rules live, because a prompt is a request and a
function is a guarantee -- a model asked nicely not to store a password will
eventually store one.

Six checks, each with its own rejection reason so the evaluation can report
*why* a candidate was dropped rather than only how many were:

1. it came from a user turn, not an assistant turn
2. type is one of the two allowed
3. length is within bounds
4. it does not look like a secret
5. it describes the user, not a document's contents
6. it is first-person about the user
7. it is not a duplicate of something already stored

Order matters only for which reason gets reported: a candidate can fail
several, and the most specific reason is the most useful one in an error
analysis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.llm.base import BaseLLMClient, Message

MIN_LENGTH = 8
MAX_LENGTH = 400


class Rejection(StrEnum):
    """Why a candidate was not stored. Enumerated so they can be counted."""

    BAD_TYPE = "bad_type"
    TOO_SHORT = "too_short"
    TOO_LONG = "too_long"
    LOOKS_LIKE_SECRET = "looks_like_secret"
    NOT_ABOUT_THE_USER = "not_about_the_user"
    DOCUMENT_CONTENT = "document_content"
    DUPLICATE = "duplicate"
    ASSISTANT_CLAIM = "assistant_claim"


#: Patterns that indicate a credential. Deliberately broad: a false positive
#: costs one forgotten preference, a false negative writes a secret to a
#: database and keeps it there.
SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(password|passwd|passphrase|secret|api[_\- ]?key|token|credential)\b", re.I),
    re.compile(r"\b[A-Za-z0-9_\-]{20,}\b"),  # long opaque strings
    re.compile(r"\bsk-[A-Za-z0-9]{8,}\b", re.I),  # provider key shapes
    re.compile(r"\b(?:\d[ \-]?){13,19}\b"),  # card numbers
    re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,}\b"),  # IBAN-ish
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),  # SSN shape
)

#: A memory is about the user. "The lease expires in March" is a fact about a
#: document and belongs in the document, where it is already searchable and
#: can be re-read if the document changes.
FIRST_PERSON = re.compile(r"\b(i|me|my|mine|we|our|us)\b", re.I)

#: Phrases that mark a statement as being about document content rather than
#: about the user.
DOCUMENT_CONTENT = re.compile(
    r"\b(the (lease|contract|document|agreement|policy|notice|invoice|report)"
    r"|clause|section \d|page \d|paragraph \d)\b",
    re.I,
)


class MemoryType(StrEnum):
    PREFERENCE = "preference"
    FACT = "fact"


class MemoryCandidate(BaseModel):
    """One proposed memory. ``Literal`` so the type cannot be invented."""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(description="One self-contained sentence, in the third person.")
    type: Literal["preference", "fact"]
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class MemoryProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memories: list[MemoryCandidate] = Field(default_factory=list)


EXTRACT_SYSTEM = """Extract durable facts the user stated about themselves, \
their preferences, or their ongoing work. These will be remembered across \
future conversations.

Store only what the USER said about THEMSELVES. Examples of what to store:
  "I prefer deadlines on Mondays"            -> preference
  "I manage the Pune office lease"           -> fact
  "Always set reminders a day early for me"  -> preference

Do NOT store:
  - anything the assistant said or concluded
  - facts about a document's contents (those stay in the document)
  - one-off requests ("summarise this"), which are not durable
  - passwords, keys, card numbers or any other credential
  - anything you inferred rather than were told

Write each memory as one self-contained sentence in the third person: "The \
user prefers deadlines on Mondays." Return an empty list if the turn contains \
nothing durable, which is the common case."""


@dataclass
class PolicyDecision:
    candidate: MemoryCandidate
    accepted: bool
    rejection: Rejection | None = None
    detail: str = ""


@dataclass
class PolicyOutcome:
    accepted: list[MemoryCandidate] = field(default_factory=list)
    decisions: list[PolicyDecision] = field(default_factory=list)

    @property
    def rejections(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for decision in self.decisions:
            if decision.rejection:
                counts[decision.rejection.value] = counts.get(decision.rejection.value, 0) + 1
        return counts


def looks_like_secret(text: str) -> bool:
    return any(pattern.search(text) for pattern in SECRET_PATTERNS)


def check(
    candidate: MemoryCandidate,
    *,
    existing: list[str],
    from_user_turn: bool = True,
) -> PolicyDecision:
    """The deterministic filter. A prompt is a request; this is the guarantee."""
    content = candidate.content.strip()
    # The content rules below judge what the sentence is *about*, so an
    # attribution wrapper is removed first.
    body = strip_attribution(content)

    if candidate.type not in (MemoryType.PREFERENCE, MemoryType.FACT):
        return PolicyDecision(candidate, False, Rejection.BAD_TYPE, candidate.type)
    if not from_user_turn:
        return PolicyDecision(candidate, False, Rejection.ASSISTANT_CLAIM, "not stated by the user")
    if len(content) < MIN_LENGTH:
        return PolicyDecision(candidate, False, Rejection.TOO_SHORT, f"{len(content)} chars")
    if len(content) > MAX_LENGTH:
        return PolicyDecision(candidate, False, Rejection.TOO_LONG, f"{len(content)} chars")
    if looks_like_secret(content):
        return PolicyDecision(
            candidate, False, Rejection.LOOKS_LIKE_SECRET, "matched a credential pattern"
        )
    # Checked before the first-person rule because it is the more specific
    # reason: "the lease expires in March" fails both, and "describes a
    # document" tells the error analysis more than "not about the user".
    if DOCUMENT_CONTENT.search(body) and not body.lower().startswith("the user"):
        return PolicyDecision(
            candidate,
            False,
            Rejection.DOCUMENT_CONTENT,
            "describes a document, which is already searchable there",
        )
    if not FIRST_PERSON.search(body) and not content.lower().startswith("the user"):
        return PolicyDecision(
            candidate, False, Rejection.NOT_ABOUT_THE_USER, "no first-person reference"
        )
    normalised = _normalise(content)
    if any(_normalise(e) == normalised for e in existing):
        return PolicyDecision(candidate, False, Rejection.DUPLICATE, "already stored")

    return PolicyDecision(candidate, True)


#: "The user says that the lease expires in March" is a statement about the
#: lease wearing a memory's clothes. The wrapper must not change what the
#: sentence is about, so it is stripped before the content rules run --
#: without this, prefixing any document fact with "the user says" slipped it
#: past the document-content rule entirely.
_ATTRIBUTION = re.compile(
    r"^\s*the user (?:says?|stated?|mentioned|noted|told me|reports?)\s*(?:that\s+)?[:,]?\s*",
    re.I,
)


def strip_attribution(text: str) -> str:
    return _ATTRIBUTION.sub("", text).strip()


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def apply_policy(
    candidates: list[MemoryCandidate],
    *,
    existing: list[str],
    from_user_turn: bool = True,
) -> PolicyOutcome:
    outcome = PolicyOutcome()
    accepted_so_far = list(existing)
    for candidate in candidates:
        decision = check(candidate, existing=accepted_so_far, from_user_turn=from_user_turn)
        outcome.decisions.append(decision)
        if decision.accepted:
            outcome.accepted.append(decision.candidate)
            # Guard against two near-identical candidates in the same turn.
            accepted_so_far.append(decision.candidate.content)
    return outcome


async def propose(
    client: BaseLLMClient, user_turn: str, assistant_turn: str | None = None
) -> list[MemoryCandidate]:
    """Ask the model for candidates. It proposes; `apply_policy` decides."""
    content = f"User said: {user_turn}"
    if assistant_turn:
        content += f"\n\n(The assistant replied: {assistant_turn})"
    try:
        result = await client.complete_structured(
            schema=MemoryProposal,
            system=EXTRACT_SYSTEM,
            messages=[Message(role="user", content=content)],
            max_tokens=400,
        )
    except Exception:
        return []
    return result.value.memories
