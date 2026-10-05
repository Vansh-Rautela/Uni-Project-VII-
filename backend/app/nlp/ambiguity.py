"""Ambiguity detection: deciding when to ask instead of guess.

Lifecycle role: the short-circuit in the request lifecycle. When this fires,
the system asks a clarifying question rather than acting on a reading it is
not confident in.

Three independent signals, combined (Section 5.4):

1. **Classifier uncertainty** -- normalised entropy over the intent
   distribution. Entropy rather than top-probability because a model split
   evenly across three plausible intents is uncertain in a way that "top
   score 0.5" does not capture.
2. **Missing required slots** -- ``set_reminder`` needs a target and a
   resolvable time; ``create_task`` needs a title. A missing slot is a
   definite gap, so it is weighted highest.
3. **Unresolved references** -- "remind me about it" with nothing for "it" to
   attach to.

They are kept separate in the output as well as combined, so the evaluation
can report which signal fires on which failure rather than only an aggregate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from app.nlp.schema_bridge import Entity

#: Slots an intent needs before it can be acted on.
REQUIRED_SLOTS: dict[str, tuple[str, ...]] = {
    "ask_document_question": (),
    "extract_information": (),
    "summarise": (),
    "compare_documents": (Entity.DOCUMENT_REF.value,),
    "create_task": (Entity.TASK_TITLE.value,),
    "update_task": (Entity.TASK_REF.value,),
    "list_tasks": (),
    "set_reminder": (Entity.TASK_REF.value, Entity.DATE_TIME_EXPR.value),
    "analyse_tasks": (),
    "chitchat_or_other": (),
}

#: compare_documents needs *two* documents, not one.
MINIMUM_COUNT: dict[tuple[str, str], int] = {
    ("compare_documents", Entity.DOCUMENT_REF.value): 2,
}

#: Intents that change state. Guessing one of these wrong writes a row.
STATE_CHANGING = frozenset({"create_task", "update_task", "set_reminder"})

#: How much each signal contributes.
#:
#: A missing slot and an unresolved reference carry the same weight because
#: they are the same kind of gap wearing different clothes: "remind me about
#: it", with nothing for "it" to attach to, is missing its task exactly as
#: much as "set a reminder" is. An earlier version weighted the reference at
#: 0.30, which meant it could never reach the threshold on its own -- so
#: "what's in there about the notice period?", with no document in context,
#: sailed through unasked. Classifier entropy stays low because it is a
#: suspicion rather than a gap (except across the write boundary, below).
WEIGHT_MISSING_SLOT = 0.55
WEIGHT_UNRESOLVED = 0.55
WEIGHT_ENTROPY = 0.15

#: Entropy alone cannot reach the threshold at WEIGHT_ENTROPY, which would
#: leave classifier uncertainty inert as a signal. It gets its own weight for
#: the case where the cost of being wrong is asymmetric: if the classifier
#: cannot separate a read-only intent from a state-changing one, guessing
#: wrong writes a row the user did not ask for. Being unsure between
#: `list_tasks` and `analyse_tasks` is cheap; being unsure between
#: `list_tasks` and `update_task` is not.
#: A flat contribution rather than a scaled one: once the classifier cannot
#: separate a read from a write, *how* uncertain it is beyond that point
#: changes nothing about whether asking is the right move.
SCORE_ENTROPY_ACROSS_WRITE_BOUNDARY = 0.50
ENTROPY_CONCERN_THRESHOLD = 0.45


#: Top-1 minus top-2. A close race between a read and a write is the
#: concerning case, and entropy cannot see it: normalised over ten classes, a
#: 52/48 split between two intents scores only 0.30 and reads as confident.
#: The margin reads it as 0.04, which is what it is.
MARGIN_CONCERN_THRESHOLD = 0.25


def top_margin(distribution: dict[str, float]) -> float:
    ranked = sorted(distribution.values(), reverse=True)
    if len(ranked) < 2:
        return 1.0
    return ranked[0] - ranked[1]


def straddles_write_boundary(
    distribution: dict[str, float], top_n: int = 3
) -> tuple[bool, list[str]]:
    """Whether the leading candidates disagree about changing state, and which."""
    ranked = sorted(distribution.items(), key=lambda kv: -kv[1])[:top_n]
    meaningful = [intent for intent, probability in ranked if probability >= 0.15]
    if len(meaningful) < 2:
        return False, []
    kinds = {intent in STATE_CHANGING for intent in meaningful}
    return len(kinds) > 1, meaningful


FRIENDLY: dict[str, str] = {
    Entity.TASK_REF.value: "which task",
    Entity.TASK_TITLE.value: "what the task should be called",
    Entity.DATE_TIME_EXPR.value: "when",
    Entity.DOCUMENT_REF.value: "which document",
}


@dataclass
class AmbiguityResult:
    score: float
    ambiguous: bool
    missing_slots: list[str] = field(default_factory=list)
    unresolved_references: list[str] = field(default_factory=list)
    entropy: float = 0.0
    clarification_question: str | None = None
    reasons: list[str] = field(default_factory=list)


def normalised_entropy(distribution: dict[str, float]) -> float:
    """Shannon entropy over the intent distribution, scaled to 0-1.

    0 means the classifier is certain; 1 means it is uniform across every
    class. Scaling by log(k) makes the number comparable across taxonomies of
    different sizes -- which means the **full** distribution must be passed,
    not just the top few, or the scale shifts underneath the threshold.
    """
    probabilities = [p for p in distribution.values() if p > 0]
    if len(probabilities) < 2:
        return 0.0
    total = sum(probabilities)
    probabilities = [p / total for p in probabilities]
    entropy = -sum(p * math.log(p) for p in probabilities)
    return min(1.0, entropy / math.log(len(distribution)))


def missing_slots(intent: str, entity_labels: list[str], unresolved_times: list[str]) -> list[str]:
    """Required slots that are absent, or present but unresolvable.

    A time expression the normaliser could not resolve ("later") counts as
    missing: a reminder needs an actual instant, not a word.
    """
    counts: dict[str, int] = {}
    for label in entity_labels:
        counts[label] = counts.get(label, 0) + 1

    missing: list[str] = []
    for slot in REQUIRED_SLOTS.get(intent, ()):
        needed = MINIMUM_COUNT.get((intent, slot), 1)
        if counts.get(slot, 0) < needed or (
            slot == Entity.DATE_TIME_EXPR.value and unresolved_times
        ):
            missing.append(slot)
    return missing


READABLE_INTENT: dict[str, str] = {
    "create_task": "create a task",
    "update_task": "change an existing task",
    "set_reminder": "set a reminder",
    "list_tasks": "show your tasks",
    "analyse_tasks": "count up your tasks",
    "ask_document_question": "answer from your documents",
    "extract_information": "pull a detail out of a document",
    "summarise": "summarise a document",
    "compare_documents": "compare documents",
}


def build_question(
    intent: str,
    missing: list[str],
    unresolved: list[str],
    unresolved_times: list[str],
    contenders: list[str] | None = None,
) -> str:
    """A question that names what is actually needed.

    Deliberately specific: "Could you tell me which task and when?" is
    actionable, "Could you clarify?" is not.
    """
    if unresolved_times and Entity.DATE_TIME_EXPR.value in missing:
        others = [FRIENDLY.get(s, s) for s in missing if s != Entity.DATE_TIME_EXPR.value]
        when = f"when exactly you mean by {unresolved_times[0]!r}"
        if others:
            return f"Could you tell me {', '.join(others)}, and {when}?"
        return f"Could you tell me {when}?"

    if missing:
        wanted = [FRIENDLY.get(slot, slot) for slot in missing]
        if len(wanted) == 1:
            return f"Could you tell me {wanted[0]}?"
        return f"Could you tell me {', '.join(wanted[:-1])} and {wanted[-1]}?"

    if unresolved:
        target = unresolved[0]
        if intent in ("set_reminder", "update_task", "list_tasks", "analyse_tasks"):
            return f"Which task do you mean by {target!r}?"
        if intent in (
            "ask_document_question",
            "extract_information",
            "summarise",
            "compare_documents",
        ):
            return f"Which document do you mean by {target!r}?"
        return f"What does {target!r} refer to?"

    if contenders and len(contenders) >= 2:
        # Name the readings rather than asking the user to guess what is
        # unclear. "Did you want me to X, or just Y?" is answerable; "could
        # you clarify?" is not.
        options = [READABLE_INTENT.get(i, i.replace("_", " ")) for i in contenders[:2]]
        return f"Did you want me to {options[0]}, or {options[1]}?"

    return "Could you say a little more about what you need?"


def detect(
    *,
    intent: str,
    distribution: dict[str, float],
    entity_labels: list[str],
    unresolved_references: list[str],
    unresolved_times: list[str],
    threshold: float = 0.5,
) -> AmbiguityResult:
    entropy = normalised_entropy(distribution)
    missing = missing_slots(intent, entity_labels, unresolved_times)

    straddles, contenders = straddles_write_boundary(distribution)
    # Either signal of uncertainty counts, because they catch different
    # shapes: entropy sees a broad spread, margin sees a two-way coin flip.
    uncertain = (
        entropy >= ENTROPY_CONCERN_THRESHOLD or top_margin(distribution) < MARGIN_CONCERN_THRESHOLD
    )
    risky_entropy = straddles and uncertain
    entropy_contribution = (
        SCORE_ENTROPY_ACROSS_WRITE_BOUNDARY if risky_entropy else WEIGHT_ENTROPY * entropy
    )
    score = min(
        1.0,
        WEIGHT_MISSING_SLOT * (1.0 if missing else 0.0)
        + WEIGHT_UNRESOLVED * (1.0 if unresolved_references else 0.0)
        + entropy_contribution,
    )
    reasons: list[str] = []
    if missing:
        reasons.append(f"missing required slot(s): {', '.join(missing)}")
    if unresolved_references:
        reasons.append(f"unresolved reference(s): {', '.join(unresolved_references)}")
    if unresolved_times:
        reasons.append(f"unresolvable time: {', '.join(unresolved_times)}")
    if risky_entropy:
        reasons.append(f"uncertain between a read and a state change (entropy {entropy:.2f})")
    elif entropy > 0.5:
        reasons.append(f"intent is uncertain (entropy {entropy:.2f})")

    ambiguous = score >= threshold
    return AmbiguityResult(
        score=round(score, 4),
        ambiguous=ambiguous,
        missing_slots=missing,
        unresolved_references=unresolved_references,
        entropy=round(entropy, 4),
        clarification_question=(
            build_question(
                intent,
                missing,
                unresolved_references,
                unresolved_times,
                contenders if risky_entropy else None,
            )
            if ambiguous
            else None
        ),
        reasons=reasons,
    )
