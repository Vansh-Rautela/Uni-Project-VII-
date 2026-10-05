"""Which agent may call which tool, and what the model is shown.

Lifecycle role: enforces D2's "an agent must be unable to call a tool outside
its allowlist (in code, not just in the prompt)". The allowlist is consulted
by the executor on every call; a prompt that merely *asks* an agent to behave
is not an enforcement mechanism.
"""

from __future__ import annotations

from app.core.llm.base import ToolSpec, json_schema_for
from app.tools.schemas import DESCRIPTIONS, INPUT_SCHEMAS, ToolName

#: Per-agent tool allowlists.
#:
#: Supervisor routes and calls nothing. Verification holds no tools either:
#: its read-backs are deterministic internal functions, never LLM proposals
#: (docs/DECISIONS.md #16).
AGENT_ALLOWLISTS: dict[str, frozenset[ToolName]] = {
    "supervisor": frozenset(),
    "knowledge": frozenset({ToolName.SEARCH_DOCUMENTS}),
    "task": frozenset(
        {
            ToolName.CREATE_TASK,
            ToolName.UPDATE_TASK,
            ToolName.LIST_TASKS,
            ToolName.SET_REMINDER,
        }
    ),
    "analysis": frozenset(
        {ToolName.SEARCH_DOCUMENTS, ToolName.COMPARE_DOCUMENTS, ToolName.TASK_STATS}
    ),
    "verification": frozenset(),
    #: Ablation 6 only: one LLM holding every tool, no supervisor. Exists so
    #: the multi-agent design can be compared against a single-agent baseline.
    "monolith": frozenset(ToolName),
}

#: Tools with a real implementation today. The rest are declared above so the
#: allowlist structure is correct from the start, but calling one returns an
#: honest "not implemented" rather than a confusing schema error.
IMPLEMENTED: dict[ToolName, int] = {
    ToolName.CREATE_TASK: 1,
    ToolName.SEARCH_DOCUMENTS: 1,
    ToolName.UPDATE_TASK: 7,
    ToolName.LIST_TASKS: 7,
    ToolName.SET_REMINDER: 7,
    ToolName.COMPARE_DOCUMENTS: 7,
    ToolName.TASK_STATS: 7,
}

CURRENT_PHASE = 1


def is_implemented(tool: ToolName) -> bool:
    return IMPLEMENTED.get(tool, 99) <= CURRENT_PHASE


def allowed_tools(agent: str) -> frozenset[ToolName]:
    return AGENT_ALLOWLISTS.get(agent, frozenset())


def tool_specs_for(agent: str, *, only_implemented: bool = True) -> list[ToolSpec]:
    """The tool definitions one agent is shown.

    An agent is never shown a tool it cannot call, so an allowlist violation
    means the model went outside what it was offered -- which is a signal
    worth recording, not a routine occurrence.
    """
    tools = sorted(allowed_tools(agent))
    return [
        ToolSpec(
            name=tool.value,
            description=DESCRIPTIONS[tool],
            input_schema=json_schema_for(INPUT_SCHEMAS[tool]),
        )
        for tool in tools
        if not only_implemented or is_implemented(tool)
    ]
