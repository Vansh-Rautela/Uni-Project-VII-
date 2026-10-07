"""The Verification agent.

Lifecycle role: stage 8. It holds **no tools**: its read-backs are
deterministic internal functions, never LLM proposals, so there is nothing for
an allowlist to permit (docs/DECISIONS.md #16).

**Phase 8 implements the checks.** The agent exists now so the graph has the
shape it will keep, and so its trace entry is honest about having run nothing
rather than absent and ambiguous. Its report is emitted with
``status="not_run"``, which the response node treats as "no verification
happened" and never as a pass.
"""

from __future__ import annotations

from app.agents.base import Agent, AgentContext
from app.agents.contracts import VerificationReport
from app.core.llm.base import Message

SYSTEM = """You check whether an assistant's response is supported by the \
evidence it cited and whether the actions it claims to have taken actually \
succeeded. Phase 8 defines this task fully."""


class VerificationAgent(Agent[VerificationReport]):
    name = "verification"
    system = SYSTEM
    contract = VerificationReport
    max_tokens = 800

    def build_messages(self, context: AgentContext) -> list[Message]:
        return [Message(role="user", content=context.instruction or context.raw_input)]

    def describe(self, result: VerificationReport) -> str:
        return f"verification {result.status}"
