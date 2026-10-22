"""Shared graph state and the trace record (Section 4.3).

Lifecycle role: the single object every node reads and writes. Its ``trace``
list is what makes the explainability requirement real -- "every response is
reconstructible from its trace" is only true if each node actually appends
what it did, including when it did nothing.
"""

from __future__ import annotations

import operator
import uuid
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.agents.contracts import (
    AnalysisResult,
    Citation,
    KnowledgeResult,
    NLPAnalysis,
    RoutingPlan,
    VerificationReport,
)
from app.tools.schemas import ToolProposal, ToolResult

StageStatus = Literal["ok", "skipped", "stub", "error"]


class TraceEvent(BaseModel):
    """One node's contribution to the record.

    ``status`` distinguishes a stage that ran from one that was stubbed or
    skipped, so a trace can never imply a capability the phase does not have.
    """

    model_config = ConfigDict(extra="forbid")

    stage: str
    agent: str | None = None
    status: StageStatus = "ok"
    summary: str = ""
    latency_ms: float = 0.0
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    enforcement: str | None = None
    repair_attempts: int = 0
    detail: dict[str, Any] = Field(default_factory=dict)


class AgentState(BaseModel):
    """Section 4.3's shared state."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # identity
    request_id: str
    user_id: uuid.UUID
    session_id: uuid.UUID
    raw_input: str

    # understanding
    nlp_analysis: NLPAnalysis | None = None
    short_term_context: list[dict[str, str]] = Field(default_factory=list)
    rolling_summary: str | None = None
    #: Antecedents carried from earlier turns, tracked at write time rather
    #: than re-derived from text each turn.
    salient_entities: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_long_term_memories: list[str] = Field(default_factory=list)

    # planning
    routing_plan: RoutingPlan | None = None
    plan_step_index: int = 0

    # agent outputs
    knowledge_result: KnowledgeResult | None = None
    analysis_result: AnalysisResult | None = None
    #: The Task agent's one-sentence description of what it proposed. Used
    #: only when the proposals actually succeeded.
    task_message: str = ""

    # tools
    tool_proposals: Annotated[list[ToolProposal], operator.add] = Field(default_factory=list)
    tool_results: Annotated[list[ToolResult], operator.add] = Field(default_factory=list)

    # verification and recovery
    verification_report: VerificationReport | None = None
    #: How many times stage 8 has sent this request back to the agents.
    #: Bounded by VerificationSettings.max_retries so a failing action
    #: cannot loop forever.
    verification_attempts: int = 0
    retry_count: int = 0

    # output
    clarification_question: str | None = None
    final_response: str | None = None
    citations: list[Citation] = Field(default_factory=list)

    # record
    trace: Annotated[list[TraceEvent], operator.add] = Field(default_factory=list)

    @property
    def total_input_tokens(self) -> int:
        return sum(e.input_tokens for e in self.trace)

    @property
    def total_output_tokens(self) -> int:
        return sum(e.output_tokens for e in self.trace)

    @property
    def total_latency_ms(self) -> float:
        return sum(e.latency_ms for e in self.trace)


#: A lifecycle node: reads the shared state, returns the keys it changed.
NodeFn = Callable[[AgentState], Awaitable[dict[str, Any]]]
