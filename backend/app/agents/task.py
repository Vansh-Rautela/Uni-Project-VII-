"""The Task agent: proposes state-changing actions.

Lifecycle role: the only agent that can change anything, and it still only
*proposes*. Every proposal goes through the validator and the deterministic
executor (D4); nothing here writes.

**Proposals are a typed contract rather than native tool calls.** Both satisfy
"the LLM only proposes", and the executor validates either identically. The
contract was chosen because it behaves the same across all four providers --
native tool calling varies in shape and in reliability between them -- and
because a Pydantic model is directly testable without a provider in the loop.

**It never computes a date.** Normalised timestamps arrive already resolved
from the temporal normaliser; the agent copies them. A model asked to work out
what "next Friday" means gets it wrong in ways nobody notices until a reminder
fires on the wrong day.
"""

from __future__ import annotations

from app.agents.base import Agent, AgentContext, render_memories, render_passages
from app.agents.contracts import TaskPlan
from app.core.llm.base import Message

SYSTEM = """You turn a user's request into concrete task actions.

Available actions:
  create_task    a new task. Needs a title. May have due_at, priority, notes.
  update_task    change an existing task. Needs task_id.
  list_tasks     read the user's tasks.
  set_reminder   attach a reminder to an existing task. Needs task_id and remind_at.

Rules:
  - Titles describe the work ("Deliver the compliance report"), not the \
request ("Add a task for the compliance report").
  - NEVER calculate a date. Absolute timestamps are supplied to you already \
resolved; copy them exactly into due_at or remind_at. If no timestamp was \
supplied, leave the field null rather than guessing.
  - Propose only what the user asked for, but all of it. A request for a task \
and a reminder is two actions: create_task, then set_reminder with task_id null \
(null means the task this request creates).
  - If the request cannot be carried out with these actions, return no \
proposals and say why in message.

message is one sentence for the user describing what you are proposing, in \
the past tense as though it has been done -- it is shown only if the actions \
succeed."""


class TaskAgent(Agent[TaskPlan]):
    name = "task"
    system = SYSTEM
    contract = TaskPlan
    max_tokens = 700

    def build_messages(self, context: AgentContext) -> list[Message]:
        times = context.extra.get("normalised_times") or []
        resolved = "\n".join(f'  "{t["expression"]}" = {t["iso"]}' for t in times if t.get("iso"))
        unresolved = [t["expression"] for t in times if not t.get("iso")]

        parts = [render_memories(context.memories)]
        if context.retrieved:
            parts.append(render_passages(context.retrieved) + "\n\n")
        if resolved:
            parts.append(f"<resolved_times>\n{resolved}\n</resolved_times>\n\n")
        if unresolved:
            parts.append(
                "<unresolved_times>\n"
                + "\n".join(f"  {u}" for u in unresolved)
                + "\nThese could not be resolved to a timestamp. Leave the "
                "corresponding field null.\n</unresolved_times>\n\n"
            )
        if context.extra.get("existing_tasks"):
            listed = "\n".join(
                f"  {t['id']}  {t['title']} ({t['status']})"
                for t in context.extra["existing_tasks"]
            )
            parts.append(f"<existing_tasks>\n{listed}\n</existing_tasks>\n\n")

        parts.append(f"Request: {context.instruction or context.standalone_query}")
        return [Message(role="user", content="".join(parts))]

    def describe(self, result: TaskPlan) -> str:
        if not result.proposals:
            return "proposed no actions"
        return "proposed " + ", ".join(p.tool for p in result.proposals)
