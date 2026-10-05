"""Reference resolution: turning "remind me about it" into a standalone query.

Lifecycle role: produces the resolved query that goes to retrieval and to the
Supervisor. Without it, a follow-up turn reaches the Knowledge agent as a
pronoun with nothing attached.

**Two implementations behind one interface**, because the specification asks
for both to be evaluated:

``RuleResolver``
    Substitutes the most recent *compatible* antecedent from short-term
    memory. Deterministic, instant, and auditable -- the trace shows exactly
    which earlier span it picked.
``LLMRewriteResolver``
    Asks the model for a self-contained rewrite. Handles ellipsis and
    constructions no rule covers, at the cost of a model call and of being
    unauditable in the same way.

One hard rule for both: **temporal expressions are copied verbatim.** If a
rewriter turns "remind me about it on the 14th" into "...on 2026-10-14" it has
done date arithmetic, which the deterministic normaliser exists to own
(docs/DECISIONS.md #19). A rewrite that alters a temporal span is rejected and
the original is kept.
"""

from __future__ import annotations

import abc
import re
from dataclasses import dataclass, field

from app.core.llm.base import BaseLLMClient, Message
from app.nlp.schema_bridge import Entity, Span

#: Pronouns and elliptical forms that need an antecedent.
REFERRING = {
    "it",
    "that",
    "this",
    "them",
    "those",
    "these",
    "one",
    "that one",
    "the previous one",
    "the same",
    "the other",
    "the other one",
    "there",
}

#: Which entity labels can satisfy which referring form. A singular pronoun
#: must not resolve to "both documents".
SINGULAR = {"it", "that", "this", "one", "that one", "the previous one", "the other one"}
PLURAL = {"them", "those", "these"}

#: Intent -> the entity labels a reference in that intent most likely means.
#: A reminder refers to a task; a document question refers to a document.
PREFERRED_BY_INTENT: dict[str, tuple[str, ...]] = {
    "set_reminder": ("TASK_REF", "TASK_TITLE", "DOCUMENT_REF"),
    "update_task": ("TASK_REF", "TASK_TITLE", "DOCUMENT_REF"),
    "create_task": ("TASK_TITLE", "DOCUMENT_REF", "TASK_REF"),
    "ask_document_question": ("DOCUMENT_REF", "TASK_REF"),
    "extract_information": ("DOCUMENT_REF", "TASK_REF"),
    "summarise": ("DOCUMENT_REF", "TASK_REF"),
    "compare_documents": ("DOCUMENT_REF",),
    "list_tasks": ("TASK_REF", "TASK_TITLE"),
    "analyse_tasks": ("TASK_REF", "TASK_TITLE"),
}
FALLBACK_ORDER = ("DOCUMENT_REF", "TASK_REF", "TASK_TITLE")

_TEMPORAL_HINT = re.compile(
    r"\b(today|tomorrow|yesterday|tonight|monday|tuesday|wednesday|thursday|friday|"
    r"saturday|sunday|next|this|last|\d{1,2}(st|nd|rd|th)|\d{1,2}:\d{2}|am|pm|"
    r"week|month|morning|evening|afternoon|noon)\b",
    re.I,
)


@dataclass
class SalientEntity:
    """An entity from an earlier turn, available as an antecedent."""

    label: str
    text: str
    turn_index: int


@dataclass
class Resolution:
    standalone_query: str
    resolved: list[tuple[str, str]] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    method: str = "none"
    note: str | None = None

    @property
    def changed(self) -> bool:
        return bool(self.resolved)


class Resolver(abc.ABC):
    name: str

    @abc.abstractmethod
    async def resolve(
        self,
        text: str,
        spans: list[Span],
        intent: str,
        salient: list[SalientEntity],
        history: list[dict[str, str]],
    ) -> Resolution: ...


def referring_spans(text: str, spans: list[Span]) -> list[Span]:
    """Referring expressions in this utterance.

    Falls back to a surface scan when the tagger produced no
    REFERENCE_PRONOUN span, so a tagger miss does not silently disable
    resolution.
    """
    tagged = [s for s in spans if s.label == Entity.REFERENCE_PRONOUN.value]
    if tagged:
        return tagged
    found: list[Span] = []
    for form in sorted(REFERRING, key=len, reverse=True):
        for match in re.finditer(rf"\b{re.escape(form)}\b", text, re.I):
            if any(f.start < match.end() and match.start() < f.end for f in found):
                continue
            found.append(
                Span(
                    label=Entity.REFERENCE_PRONOUN.value,
                    start=match.start(),
                    end=match.end(),
                    text=match.group(),
                )
            )
    return sorted(found, key=lambda s: s.start)


class RuleResolver(Resolver):
    """Most-recent-compatible-antecedent substitution."""

    name = "rule"

    async def resolve(
        self,
        text: str,
        spans: list[Span],
        intent: str,
        salient: list[SalientEntity],
        history: list[dict[str, str]],  # noqa: ARG002
    ) -> Resolution:
        references = referring_spans(text, spans)
        if not references:
            return Resolution(standalone_query=text, method=self.name)
        if not salient:
            return Resolution(
                standalone_query=text,
                unresolved=[s.text for s in references],
                method=self.name,
                note="nothing in short-term memory to resolve against",
            )

        preferred = PREFERRED_BY_INTENT.get(intent, FALLBACK_ORDER)
        used: set[tuple[str, str]] = set()
        resolved: list[tuple[str, str]] = []
        unresolved: list[str] = []
        # Rebuild right-to-left so earlier offsets stay valid as we substitute.
        rewritten = text
        for span in sorted(references, key=lambda s: s.start, reverse=True):
            antecedent = self._pick(span.text.lower(), preferred, salient, used)
            if antecedent is None:
                unresolved.append(span.text)
                continue
            used.add((antecedent.label, antecedent.text))
            resolved.append((span.text, antecedent.text))
            rewritten = rewritten[: span.start] + antecedent.text + rewritten[span.end :]

        return Resolution(
            standalone_query=rewritten,
            resolved=list(reversed(resolved)),
            unresolved=unresolved,
            method=self.name,
        )

    @staticmethod
    def _pick(
        form: str,
        preferred: tuple[str, ...],
        salient: list[SalientEntity],
        used: set[tuple[str, str]],
    ) -> SalientEntity | None:
        """Most recent entity of a preferred label, not already consumed."""
        wants_plural = form in PLURAL
        candidates = [
            entity
            for entity in sorted(salient, key=lambda e: -e.turn_index)
            if (entity.label, entity.text) not in used
        ]
        for label in (*preferred, *FALLBACK_ORDER):
            for entity in candidates:
                if entity.label != label:
                    continue
                looks_plural = entity.text.lower().startswith(("both ", "all ")) or (
                    entity.text.lower().endswith("s") and not entity.text.lower().endswith("ss")
                )
                if wants_plural and not looks_plural:
                    continue
                if not wants_plural and entity.text.lower().startswith(("both ", "all ")):
                    continue
                return entity
        return None


REWRITE_SYSTEM = """Rewrite the user's latest message so it stands alone \
without the conversation.

Replace pronouns and elliptical references ("it", "that", "the same", "the \
previous one") with what they refer to, taken from the conversation above.

Copy every date and time expression EXACTLY as the user wrote it. Do not \
convert "next Friday" or "the 14th" into a calendar date -- that is handled \
elsewhere, and changing it causes errors.

If nothing needs replacing, return the message unchanged. Reply with the \
rewritten message only, no explanation."""


class LLMRewriteResolver(Resolver):
    """Model rewrite, with the temporal-preservation rule enforced in code."""

    name = "llm_rewrite"

    def __init__(self, client: BaseLLMClient) -> None:
        self._client = client

    async def resolve(
        self,
        text: str,
        spans: list[Span],
        intent: str,  # noqa: ARG002
        salient: list[SalientEntity],  # noqa: ARG002
        history: list[dict[str, str]],
    ) -> Resolution:
        references = referring_spans(text, spans)
        if not references or not history:
            return Resolution(standalone_query=text, method=self.name)

        transcript = "\n".join(f"{turn['role']}: {turn['content']}" for turn in history[-6:])
        try:
            completion = await self._client.complete(
                system=REWRITE_SYSTEM,
                messages=[
                    Message(
                        role="user",
                        content=f"Conversation:\n{transcript}\n\nLatest message: {text}",
                    )
                ],
                max_tokens=160,
            )
        except Exception as exc:
            return Resolution(
                standalone_query=text,
                unresolved=[s.text for s in references],
                method=self.name,
                note=f"rewrite unavailable: {exc}",
            )

        rewritten = completion.text.strip().strip('"')
        problem = _rejects_rewrite(text, rewritten)
        if problem:
            # Keep the original rather than accept a rewrite that changed
            # something it had no business changing.
            return Resolution(
                standalone_query=text,
                unresolved=[s.text for s in references],
                method=self.name,
                note=f"rewrite rejected: {problem}",
            )

        still_referring = referring_spans(rewritten, [])
        return Resolution(
            standalone_query=rewritten,
            resolved=[(s.text, "(rewritten)") for s in references]
            if rewritten.lower() != text.lower()
            else [],
            unresolved=[s.text for s in still_referring],
            method=self.name,
        )


#: Words carried by almost any sentence; their presence says nothing about
#: whether one sentence is a rewrite of another.
_STOPWORDS = frozenset(
    (
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "do",
        "does",
        "did",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "and",
        "or",
        "if",
        "it",
        "that",
        "this",
        "these",
        "those",
        "my",
        "your",
        "our",
        "their",
        "me",
        "you",
        "we",
        "they",
        "i",
    )
)


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS}


def _rejects_rewrite(original: str, rewritten: str) -> str | None:
    """Reasons to discard a rewrite rather than trust it."""
    if not rewritten:
        return "empty"
    if len(rewritten) > len(original) * 4 + 80:
        return "far longer than the original; likely an explanation, not a rewrite"
    original_temporal = {m.group().lower() for m in _TEMPORAL_HINT.finditer(original)}
    rewritten_temporal = {m.group().lower() for m in _TEMPORAL_HINT.finditer(rewritten)}
    missing = original_temporal - rewritten_temporal
    if missing:
        return f"dropped or altered temporal wording: {', '.join(sorted(missing))}"
    if re.search(r"\b\d{4}-\d{2}-\d{2}\b", rewritten) and not re.search(
        r"\b\d{4}-\d{2}-\d{2}\b", original
    ):
        return "converted a date expression to a calendar date"

    # A rewrite replaces the pronoun and keeps everything else. One that
    # shares none of the original's content words is not a rewrite at all --
    # it is the model answering the question, or continuing the conversation.
    # Observed in practice: "And when is it payable?" came back as "On the
    # first day of each month", which is an answer wearing a rewrite's clothes
    # and would have gone to retrieval as the user's query.
    original_words = _content_words(original)
    if original_words:
        kept = original_words & _content_words(rewritten)
        if not kept:
            return "shares no content word with the original; not a rewrite"
    return None
