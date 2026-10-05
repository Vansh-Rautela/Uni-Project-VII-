"""Multi-turn dialogues (reference resolution) and the ambiguity set.

Lifecycle role: the two labelled sets the single-turn data cannot provide.

**Multi-turn.** Each dialogue's second turn contains a pronoun or elliptical
reference whose antecedent is in the first turn. The label is a *link* --
which span in which earlier turn -- plus the resolved standalone query. That
is the right shape because resolution accuracy is a property of the link, not
of a span, and it keeps the measurement independent of entity F1.

**Ambiguity.** Utterances labelled ambiguous or clear, with the specific
reason. The three signals the detector combines are classifier entropy,
missing required slots, and unresolved references; this set labels the latter
two directly so each can be measured on its own rather than only in
aggregate.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from nlp.data.fillers import DATE_TIME_EXPR, DOCUMENT_REF, EXTRACT_TARGET, TASK_REF, TASK_TITLE
from nlp.schema import Intent, Span

DATA_DIR = Path(__file__).resolve().parent


@dataclass
class DialogueTurn:
    text: str
    intent: str
    spans: list[dict[str, object]] = field(default_factory=list)


@dataclass
class Reference:
    """A pronoun in a later turn pointing at a span in an earlier one."""

    turn: int
    span: dict[str, object]
    antecedent_turn: int
    antecedent_span: dict[str, object]
    #: What the referring turn means once resolved. This is what goes to
    #: retrieval, and what the LLM rewrite baseline is scored against.
    resolved_query: str
    kind: str  # pronoun | ellipsis | definite_description


@dataclass
class Dialogue:
    id: str
    turns: list[DialogueTurn]
    reference: Reference
    source: str = "template"
    hand_reviewed: bool = False


def span(label: str, text: str, inside: str) -> dict[str, object]:
    start = inside.index(text)
    s = Span(label=label, start=start, end=start + len(text), text=text)
    s.validate(inside)
    return asdict(s)


#: (first turn, first intent, antecedent label, second turn, second intent,
#:  pronoun, resolved second turn, kind)
PATTERNS: tuple[tuple[str, Intent, str, str, Intent, str, str, str], ...] = (
    (
        "What is {TARGET} in {DOC}?",
        Intent.EXTRACT_INFORMATION,
        "DOCUMENT_REF",
        "Create a reminder for it {WHEN}.",
        Intent.SET_REMINDER,
        "it",
        "Create a reminder for {TARGET} in {DOC} {WHEN}.",
        "pronoun",
    ),
    (
        "When is {TARGET} in {DOC}?",
        Intent.EXTRACT_INFORMATION,
        "DOCUMENT_REF",
        "Add a task for that.",
        Intent.CREATE_TASK,
        "that",
        "Add a task for {TARGET} in {DOC}.",
        "pronoun",
    ),
    (
        "Summarise {DOC}.",
        Intent.SUMMARISE,
        "DOCUMENT_REF",
        "What does it say about the deadline?",
        Intent.ASK_DOCUMENT_QUESTION,
        "it",
        "What does {DOC} say about the deadline?",
        "pronoun",
    ),
    (
        "I added {TITLE} to my list.",
        Intent.CREATE_TASK,
        "TASK_TITLE",
        "Remind me about it {WHEN}.",
        Intent.SET_REMINDER,
        "it",
        "Remind me about {TITLE} {WHEN}.",
        "pronoun",
    ),
    (
        "Show me {TASK}.",
        Intent.LIST_TASKS,
        "TASK_REF",
        "Mark that one done.",
        Intent.UPDATE_TASK,
        "that one",
        "Mark {TASK} done.",
        "definite_description",
    ),
    (
        "What's in {DOC}?",
        Intent.ASK_DOCUMENT_QUESTION,
        "DOCUMENT_REF",
        "And the previous one?",
        Intent.ASK_DOCUMENT_QUESTION,
        "the previous one",
        "What's in the previous document?",
        "ellipsis",
    ),
    (
        "Compare {DOC} with the renewal.",
        Intent.COMPARE_DOCUMENTS,
        "DOCUMENT_REF",
        "Summarise the same.",
        Intent.SUMMARISE,
        "the same",
        "Summarise the comparison of {DOC} with the renewal.",
        "ellipsis",
    ),
    (
        "Set up {TITLE}.",
        Intent.CREATE_TASK,
        "TASK_TITLE",
        "Make this high priority.",
        Intent.UPDATE_TASK,
        "this",
        "Make {TITLE} high priority.",
        "pronoun",
    ),
    (
        "Find {TARGET} in {DOC}.",
        Intent.EXTRACT_INFORMATION,
        "DOCUMENT_REF",
        "Do the same for the renewal.",
        Intent.EXTRACT_INFORMATION,
        "the same",
        "Find {TARGET} in the renewal.",
        "ellipsis",
    ),
    (
        "Is {TASK} still open?",
        Intent.LIST_TASKS,
        "TASK_REF",
        "Push it to {WHEN}.",
        Intent.UPDATE_TASK,
        "it",
        "Push {TASK} to {WHEN}.",
        "pronoun",
    ),
)


def build_dialogues(seed: int, target: int) -> list[Dialogue]:
    rng = random.Random(seed)
    dialogues: list[Dialogue] = []
    seen: set[str] = set()
    attempts = 0

    while len(dialogues) < target and attempts < target * 40:
        attempts += 1
        first, i1, label, second, i2, pronoun, resolved, kind = rng.choice(PATTERNS)
        values = {
            "DOC": rng.choice(DOCUMENT_REF),
            "TARGET": rng.choice(EXTRACT_TARGET),
            "TITLE": rng.choice(TASK_TITLE),
            "TASK": rng.choice(TASK_REF),
            "WHEN": rng.choice(DATE_TIME_EXPR),
        }
        turn_one = first.format(**values)
        turn_two = second.format(**values)
        resolved_text = resolved.format(**values)

        key = f"{turn_one}||{turn_two}"
        if key in seen:
            continue
        seen.add(key)

        antecedent_text = (
            values["DOC"]
            if label == "DOCUMENT_REF"
            else (values["TITLE"] if label == "TASK_TITLE" else values["TASK"])
        )
        if antecedent_text not in turn_one or pronoun not in turn_two:
            continue  # pragma: no cover - guards a template typo

        dialogues.append(
            Dialogue(
                id=f"dlg-{len(dialogues) + 1:04d}",
                turns=[
                    DialogueTurn(
                        text=turn_one,
                        intent=i1.value,
                        spans=[span(label, antecedent_text, turn_one)],
                    ),
                    DialogueTurn(
                        text=turn_two,
                        intent=i2.value,
                        spans=[span("REFERENCE_PRONOUN", pronoun, turn_two)],
                    ),
                ],
                reference=Reference(
                    turn=1,
                    span=span("REFERENCE_PRONOUN", pronoun, turn_two),
                    antecedent_turn=0,
                    antecedent_span=span(label, antecedent_text, turn_one),
                    resolved_query=resolved_text,
                    kind=kind,
                ),
            )
        )
    return dialogues


# --- ambiguity ------------------------------------------------------------


@dataclass
class AmbiguityExample:
    id: str
    text: str
    intent: str
    ambiguous: bool
    missing_slots: list[str]
    unresolved_reference: bool
    reason: str
    clarification: str | None = None


#: (text template, intent, missing slots, has an unresolved reference, reason)
AMBIGUOUS: tuple[tuple[str, Intent, tuple[str, ...], bool, str], ...] = (
    (
        "Remind me about it.",
        Intent.SET_REMINDER,
        ("TASK_REF", "DATE_TIME_EXPR"),
        True,
        "no task named and no time given, and 'it' has no antecedent",
    ),
    (
        "Set a reminder.",
        Intent.SET_REMINDER,
        ("TASK_REF", "DATE_TIME_EXPR"),
        False,
        "neither the task nor the time is specified",
    ),
    (
        "Remind me {WHEN}.",
        Intent.SET_REMINDER,
        ("TASK_REF",),
        False,
        "a time but no task to attach it to",
    ),
    (
        "Remind me about {TASK}.",
        Intent.SET_REMINDER,
        ("DATE_TIME_EXPR",),
        False,
        "a task but no time",
    ),
    (
        "Update that.",
        Intent.UPDATE_TASK,
        ("TASK_REF",),
        True,
        "'that' has no antecedent and no task is named",
    ),
    ("Mark it done.", Intent.UPDATE_TASK, ("TASK_REF",), True, "'it' has no antecedent"),
    ("Change the priority.", Intent.UPDATE_TASK, ("TASK_REF",), False, "no task identified"),
    ("Add a task.", Intent.CREATE_TASK, ("TASK_TITLE",), False, "no title for the task"),
    (
        "Create one for that.",
        Intent.CREATE_TASK,
        ("TASK_TITLE",),
        True,
        "'that' has no antecedent and there is no title",
    ),
    (
        "Compare them.",
        Intent.COMPARE_DOCUMENTS,
        ("DOCUMENT_REF",),
        True,
        "'them' has no antecedent; no documents named",
    ),
    (
        "Compare it with the other one.",
        Intent.COMPARE_DOCUMENTS,
        ("DOCUMENT_REF",),
        True,
        "neither document is identified",
    ),
    ("What does it say?", Intent.ASK_DOCUMENT_QUESTION, (), True, "'it' has no antecedent"),
    ("Summarise that.", Intent.SUMMARISE, (), True, "'that' has no antecedent"),
    ("Do the same.", Intent.EXTRACT_INFORMATION, (), True, "elliptical with nothing to copy from"),
    (
        "And the previous one?",
        Intent.ASK_DOCUMENT_QUESTION,
        (),
        True,
        "elliptical follow-up with no prior turn",
    ),
    (
        "Can you remind me?",
        Intent.SET_REMINDER,
        ("TASK_REF", "DATE_TIME_EXPR"),
        False,
        "neither the task nor the time is specified",
    ),
    (
        "Reminder please.",
        Intent.SET_REMINDER,
        ("TASK_REF", "DATE_TIME_EXPR"),
        False,
        "no task and no time",
    ),
    (
        "Set one for {WHEN}.",
        Intent.SET_REMINDER,
        ("TASK_REF",),
        True,
        "'one' has no antecedent; no task named",
    ),
    (
        "Remind me about this later.",
        Intent.SET_REMINDER,
        ("TASK_REF", "DATE_TIME_EXPR"),
        True,
        "'this' has no antecedent and 'later' is not a resolvable time",
    ),
    (
        "Nudge me about it sometime.",
        Intent.SET_REMINDER,
        ("TASK_REF", "DATE_TIME_EXPR"),
        True,
        "'it' has no antecedent and 'sometime' is not resolvable",
    ),
    (
        "Make a task for it.",
        Intent.CREATE_TASK,
        ("TASK_TITLE",),
        True,
        "'it' has no antecedent and there is no title",
    ),
    ("New task.", Intent.CREATE_TASK, ("TASK_TITLE",), False, "no title for the task"),
    ("Add that to my list.", Intent.CREATE_TASK, ("TASK_TITLE",), True, "'that' has no antecedent"),
    (
        "Add a {PRIORITY_WORD} one.",
        Intent.CREATE_TASK,
        ("TASK_TITLE",),
        False,
        "a priority but no title",
    ),
    (
        "Put it on the list for {WHEN}.",
        Intent.CREATE_TASK,
        ("TASK_TITLE",),
        True,
        "'it' has no antecedent",
    ),
    ("Change it.", Intent.UPDATE_TASK, ("TASK_REF",), True, "'it' has no antecedent"),
    (
        "Mark them all {STATUS_WORD}.",
        Intent.UPDATE_TASK,
        ("TASK_REF",),
        True,
        "'them' has no antecedent; a bulk update needs explicit targets",
    ),
    (
        "Push it back.",
        Intent.UPDATE_TASK,
        ("TASK_REF", "DATE_TIME_EXPR"),
        True,
        "'it' has no antecedent and no new date is given",
    ),
    (
        "Reschedule that one.",
        Intent.UPDATE_TASK,
        ("TASK_REF", "DATE_TIME_EXPR"),
        True,
        "'that one' has no antecedent and no new date",
    ),
    ("Move it to {WHEN}.", Intent.UPDATE_TASK, ("TASK_REF",), True, "'it' has no antecedent"),
    (
        "Set the deadline.",
        Intent.UPDATE_TASK,
        ("TASK_REF", "DATE_TIME_EXPR"),
        False,
        "neither the task nor the deadline is given",
    ),
    ("Which is stricter?", Intent.COMPARE_DOCUMENTS, ("DOCUMENT_REF",), True, "no documents named"),
    ("Diff these.", Intent.COMPARE_DOCUMENTS, ("DOCUMENT_REF",), True, "'these' has no antecedent"),
    (
        "Compare {DOC} with the other.",
        Intent.COMPARE_DOCUMENTS,
        ("DOCUMENT_REF",),
        True,
        "only one document is identified",
    ),
    (
        "How do they differ?",
        Intent.COMPARE_DOCUMENTS,
        ("DOCUMENT_REF",),
        True,
        "'they' has no antecedent",
    ),
    (
        "What's in there about {TARGET}?",
        Intent.ASK_DOCUMENT_QUESTION,
        (),
        True,
        "'there' has no antecedent document",
    ),
    ("Does it mention {TARGET}?", Intent.ASK_DOCUMENT_QUESTION, (), True, "'it' has no antecedent"),
    (
        "Anything about that in the file?",
        Intent.ASK_DOCUMENT_QUESTION,
        (),
        True,
        "'that' has no antecedent and 'the file' is not identified",
    ),
    ("Summarise it.", Intent.SUMMARISE, (), True, "'it' has no antecedent"),
    ("Give me the short version.", Intent.SUMMARISE, (), True, "no document identified"),
    (
        "Same for the other one.",
        Intent.EXTRACT_INFORMATION,
        (),
        True,
        "elliptical with no prior turn to copy from",
    ),
    (
        "And {TARGET}?",
        Intent.EXTRACT_INFORMATION,
        (),
        True,
        "elliptical follow-up with no document in context",
    ),
    ("Pull that out too.", Intent.EXTRACT_INFORMATION, (), True, "'that' has no antecedent"),
    ("Show me those.", Intent.LIST_TASKS, (), True, "'those' has no antecedent filter"),
    ("How many of them?", Intent.ANALYSE_TASKS, (), True, "'them' has no antecedent"),
)

CLEAR: tuple[tuple[str, Intent], ...] = (
    ("Remind me about {TASK} {WHEN}.", Intent.SET_REMINDER),
    ("Set a reminder for {TASK} on {WHEN}.", Intent.SET_REMINDER),
    ("Add a task to {TITLE}.", Intent.CREATE_TASK),
    ("Create a task to {TITLE} by {WHEN}.", Intent.CREATE_TASK),
    ("Mark {TASK} as done.", Intent.UPDATE_TASK),
    ("Move {TASK} to {WHEN}.", Intent.UPDATE_TASK),
    ("What is {TARGET} in {DOC}?", Intent.EXTRACT_INFORMATION),
    ("Summarise {DOC}.", Intent.SUMMARISE),
    ("Compare {DOC} and the renewal agreement.", Intent.COMPARE_DOCUMENTS),
    ("Show me my open tasks.", Intent.LIST_TASKS),
    ("How many tasks are overdue?", Intent.ANALYSE_TASKS),
    ("What does {DOC} say about termination?", Intent.ASK_DOCUMENT_QUESTION),
    ("Remind me about {TASK} at 9am.", Intent.SET_REMINDER),
    ("Add a high priority task to {TITLE}.", Intent.CREATE_TASK),
    ("Mark {TASK} as in progress.", Intent.UPDATE_TASK),
    ("Reschedule {TASK} for {WHEN}.", Intent.UPDATE_TASK),
    ("Find {TARGET} in {DOC}.", Intent.EXTRACT_INFORMATION),
    ("Summarise the termination section of {DOC}.", Intent.SUMMARISE),
    ("List my high priority tasks.", Intent.LIST_TASKS),
    ("What do I have due {WHEN}?", Intent.LIST_TASKS),
    ("Break my tasks down by priority.", Intent.ANALYSE_TASKS),
    ("How many tasks did I finish this month?", Intent.ANALYSE_TASKS),
    ("Compare {DOC} and the vendor notice on payment terms.", Intent.COMPARE_DOCUMENTS),
    ("Does {DOC} mention {TARGET}?", Intent.ASK_DOCUMENT_QUESTION),
)


def build_ambiguity(seed: int, target: int) -> list[AmbiguityExample]:
    rng = random.Random(seed + 7)
    out: list[AmbiguityExample] = []
    seen: set[str] = set()

    def values() -> dict[str, str]:
        return {
            "DOC": rng.choice(DOCUMENT_REF),
            "TARGET": rng.choice(EXTRACT_TARGET),
            "TITLE": rng.choice(TASK_TITLE),
            "TASK": rng.choice(TASK_REF),
            "WHEN": rng.choice(DATE_TIME_EXPR),
            "PRIORITY_WORD": rng.choice(("high priority", "urgent", "low priority")),
            "STATUS_WORD": rng.choice(("done", "complete", "cancelled")),
        }

    attempts = 0
    while len(out) < target and attempts < target * 40:
        attempts += 1
        want_ambiguous = len(out) % 2 == 0
        if want_ambiguous:
            template, intent, slots, unresolved, reason = rng.choice(AMBIGUOUS)
            text = template.format(**values())
            missing = list(slots)
        else:
            template, intent = rng.choice(CLEAR)
            text = template.format(**values())
            missing, unresolved, reason = [], False, "all required slots are present"

        if text in seen:
            continue
        seen.add(text)
        out.append(
            AmbiguityExample(
                id=f"amb-{len(out) + 1:04d}",
                text=text,
                intent=intent.value,
                ambiguous=want_ambiguous,
                missing_slots=missing,
                unresolved_reference=unresolved,
                reason=reason,
                clarification=_clarification(missing, unresolved) if want_ambiguous else None,
            )
        )
    return out


def _clarification(missing: list[str], unresolved: bool) -> str:
    if unresolved and not missing:
        return "Which one do you mean?"
    friendly = {
        "TASK_REF": "which task",
        "TASK_TITLE": "what the task should be called",
        "DATE_TIME_EXPR": "when",
        "DOCUMENT_REF": "which document",
    }
    wanted = [friendly.get(slot, slot) for slot in missing]
    if len(wanted) == 1:
        return f"Could you tell me {wanted[0]}?"
    return f"Could you tell me {', '.join(wanted[:-1])} and {wanted[-1]}?"


def split_three(items: list, seed: int) -> dict[str, list]:
    rng = random.Random(seed + 11)
    shuffled = list(items)
    rng.shuffle(shuffled)
    n_train = int(len(shuffled) * 0.70)
    n_val = int(len(shuffled) * 0.15)
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def write(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20251005)
    parser.add_argument("--dialogues", type=int, default=240)
    parser.add_argument("--ambiguity", type=int, default=260)
    args = parser.parse_args()

    dialogues = build_dialogues(args.seed, args.dialogues)
    for name, rows in split_three(dialogues, args.seed).items():
        write(DATA_DIR / "multi_turn" / f"{name}.jsonl", rows)

    ambiguity = build_ambiguity(args.seed, args.ambiguity)
    for name, rows in split_three(ambiguity, args.seed).items():
        write(DATA_DIR / "ambiguity" / f"{name}.jsonl", rows)

    kinds = Counter(d.reference.kind for d in dialogues)
    print(f"multi-turn dialogues: {len(dialogues)}  kinds={dict(kinds)}")
    labels = Counter(a.ambiguous for a in ambiguity)
    print(f"ambiguity examples:   {len(ambiguity)}  ambiguous={labels[True]} clear={labels[False]}")
    unresolved = sum(1 for a in ambiguity if a.unresolved_reference)
    print(f"  with an unresolved reference: {unresolved}")
    print(f"  with missing slots:           {sum(1 for a in ambiguity if a.missing_slots)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
