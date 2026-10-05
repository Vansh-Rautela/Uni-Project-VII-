"""LLM few-shot baseline for intent, through the project's own LLMClient.

Lifecycle role: the "just ask the model" comparison the whole NLP layer exists
to be measured against.

Two properties worth stating plainly:

* It goes through ``LLMClient``, so it uses the same structured-output
  enforcement every agent uses. The intent field is a ``Literal``, so on a
  constrained-decoding provider the model cannot invent a class.
* Its exemplars come from the **training split of the same template
  distribution** the test set was drawn from. That advantages this baseline,
  and the advantage runs *against* the project's thesis that fine-tuning
  helps. Stated in the dataset card rather than left implicit.
"""

from __future__ import annotations

import asyncio
import random
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.core.llm.base import BaseLLMClient, Message
from nlp.schema import INTENTS, Example

IntentLiteral = Literal[
    "ask_document_question",
    "extract_information",
    "summarise",
    "compare_documents",
    "create_task",
    "update_task",
    "list_tasks",
    "set_reminder",
    "analyse_tasks",
    "chitchat_or_other",
]


class IntentPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: IntentLiteral


SYSTEM = """You classify a single user request to a document-and-task assistant \
into exactly one intent.

ask_document_question  an open question answered from a document's content
extract_information    pull one specific fact or field out of a document
summarise              condense a document or a section of one
compare_documents      compare two or more documents
create_task            add a new task or to-do
update_task            change an existing task (status, priority, due date)
list_tasks             show the user's tasks, optionally filtered
set_reminder           attach a reminder to an existing task
analyse_tasks          count or aggregate over tasks ("how many are overdue")
chitchat_or_other      greetings, thanks, questions about you, anything out of scope

Pick the single best fit. A request that both reads a document and creates a \
task is labelled by what it asks for first.

{examples}"""


def build_examples(train_set: list[Example], per_intent: int, seed: int) -> str:
    """One block of exemplars, balanced across intents and seeded."""
    rng = random.Random(seed)
    by_intent: dict[str, list[Example]] = {}
    for example in train_set:
        by_intent.setdefault(example.intent, []).append(example)

    lines = ["Examples:"]
    for intent in INTENTS:
        pool = by_intent.get(intent, [])
        for example in rng.sample(pool, min(per_intent, len(pool))):
            lines.append(f"  {example.text}  ->  {intent}")
    return "\n".join(lines)


async def predict_many(
    client: BaseLLMClient,
    texts: list[str],
    train_set: list[Example],
    *,
    shots_per_intent: int = 2,
    concurrency: int = 4,
    seed: int = 20251005,
) -> tuple[list[str], dict[str, int]]:
    """Classify every text. Returns predictions and call statistics.

    A failed call yields ``chitchat_or_other`` rather than crashing the run,
    and the failure count is reported -- a baseline that silently dropped its
    hard cases would score better than it deserves.
    """
    system = SYSTEM.format(examples=build_examples(train_set, shots_per_intent, seed))
    semaphore = asyncio.Semaphore(concurrency)
    stats: dict[str, int] = {"failures": 0, "repairs": 0, "input_tokens": 0, "output_tokens": 0}

    async def one(text: str) -> str:
        async with semaphore:
            try:
                result = await client.complete_structured(
                    schema=IntentPrediction,
                    system=system,
                    messages=[Message(role="user", content=text)],
                    max_tokens=64,
                )
            except Exception:  # count the failure; never crash the run
                stats["failures"] += 1
                return "chitchat_or_other"
            stats["repairs"] += result.completion.repair_attempts
            stats["input_tokens"] += result.completion.usage.input_tokens
            stats["output_tokens"] += result.completion.usage.output_tokens
            return result.value.intent

    predictions = await asyncio.gather(*(one(t) for t in texts))
    return list(predictions), stats
