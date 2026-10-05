"""Keyword and pattern baseline for intent.

Lifecycle role: the floor. If a trained model cannot beat ordered keyword
rules by a clear margin, the training was not worth doing — which is a result
worth reporting either way.

Rules are ordered and the first match wins, so more specific patterns come
first. This is a genuinely simple system and the report calls it that.
"""

from __future__ import annotations

import re

from nlp.schema import Intent

#: (compiled pattern, intent). Order matters: first match wins.
RULES: list[tuple[re.Pattern[str], Intent]] = [
    # Comparison before anything else: "compare X and Y" also contains "X".
    (
        re.compile(r"\b(compare|diff|different between|contrast|side by side|vs\.?)\b", re.I),
        Intent.COMPARE_DOCUMENTS,
    ),
    (
        re.compile(r"\b(which is stricter|are the .* the same|how do .* differ)\b", re.I),
        Intent.COMPARE_DOCUMENTS,
    ),
    # Reminders before task creation: "remind me" implies an existing task.
    (re.compile(r"\b(remind|reminder|nudge me|ping me)\b", re.I), Intent.SET_REMINDER),
    # Counting before listing: "how many" is an aggregate, not a list.
    (
        re.compile(
            r"\b(how many|count|breakdown|break .* down|distribution|what share|"
            r"what proportion|statistics|stats|average)\b",
            re.I,
        ),
        Intent.ANALYSE_TASKS,
    ),
    (
        re.compile(
            r"\b(mark|change|update|move|reschedule|push|bump|reassign|set)\b.*"
            r"\b(task|one|it|that|this|them)\b",
            re.I,
        ),
        Intent.UPDATE_TASK,
    ),
    (
        re.compile(
            r"\b(is|are)\b.*\b(done|complete|open|overdue|cancelled|in progress)\b.*\bnow\b", re.I
        ),
        Intent.UPDATE_TASK,
    ),
    (
        re.compile(
            r"\b(create a task|add a task|new task|todo|to-do|make a .*task|"
            r"add .* to my list|put .* on the list|make a task)\b",
            re.I,
        ),
        Intent.CREATE_TASK,
    ),
    (
        re.compile(
            r"\b(show|list|what.s on my list|what do i have|pull up|anything due|"
            r"what have i got|tasks\?|what.s left)\b",
            re.I,
        ),
        Intent.LIST_TASKS,
    ),
    (
        re.compile(
            r"\b(summari[sz]e|summary|tldr|tl;dr|overview|key points|brief me|"
            r"sum up|short version)\b",
            re.I,
        ),
        Intent.SUMMARISE,
    ),
    (
        re.compile(
            r"\b(what is|when is|find|extract|pull out|get me|tell me|what date|"
            r"who signed|i need)\b",
            re.I,
        ),
        Intent.EXTRACT_INFORMATION,
    ),
    (
        re.compile(
            r"\b(what does|does .* (say|cover|mention)|explain|who is responsible|"
            r"what are the|any mention|is .* mentioned)\b",
            re.I,
        ),
        Intent.ASK_DOCUMENT_QUESTION,
    ),
]

#: Short social utterances fall through to chitchat.
CHITCHAT_HINTS = re.compile(
    r"^(hi|hello|hey|thanks|thank you|cheers|ok|okay|got it|bye|see you|morning|"
    r"good (morning|afternoon)|never mind|no worries|perfect)\b",
    re.I,
)


def predict(text: str) -> str:
    stripped = text.strip()
    if CHITCHAT_HINTS.match(stripped):
        return Intent.CHITCHAT_OR_OTHER.value
    for pattern, intent in RULES:
        if pattern.search(stripped):
            return intent.value
    return Intent.CHITCHAT_OR_OTHER.value


def predict_many(texts: list[str]) -> list[str]:
    return [predict(t) for t in texts]
