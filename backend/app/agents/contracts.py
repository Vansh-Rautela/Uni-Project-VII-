"""Typed messages between layers and between agents.

Lifecycle role: the contracts of D2. Agents hand each other these models, never
free text.

**Every closed-value field here is a ``Literal``, never a bare ``str``.** This
is not style. Measured on this project's own models: asked for ``agent: str``,
a 7B local model answered "Legal Specialist"; with a ``Literal`` of the three
real agents it answered "task". A ``Literal`` compiles into the provider's
decoding grammar, so it constrains meaning and not merely syntax. Numeric
bounds do not compile into the grammar and rely on validation plus the repair
loop (docs/DECISIONS.md #7, #8).
"""

from __future__ import annotations

import uuid
from enum import StrEnum
from typing import Annotated, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field


class Intent(StrEnum):
    """The ten intents. Each maps 1:1 onto an agent and a tool, so intent
    accuracy predicts routing accuracy (docs/DECISIONS.md #20)."""

    ASK_DOCUMENT_QUESTION = "ask_document_question"
    EXTRACT_INFORMATION = "extract_information"
    SUMMARISE = "summarise"
    COMPARE_DOCUMENTS = "compare_documents"
    CREATE_TASK = "create_task"
    UPDATE_TASK = "update_task"
    LIST_TASKS = "list_tasks"
    SET_REMINDER = "set_reminder"
    ANALYSE_TASKS = "analyse_tasks"
    CHITCHAT_OR_OTHER = "chitchat_or_other"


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

AgentName = Literal["knowledge", "task", "analysis", "verification"]

EntityLabel = Literal[
    "DOCUMENT_REF",
    "TASK_REF",
    "TASK_TITLE",
    "DATE_TIME_EXPR",
    "PRIORITY",
    "STATUS",
    "PERSON",
    "REFERENCE_PRONOUN",
]

#: Which agent handles each intent. The Supervisor may override this prior and
#: must record why; overrides are a measured signal (Section 4.2).
INTENT_TO_AGENT: dict[Intent, AgentName | None] = {
    Intent.ASK_DOCUMENT_QUESTION: "knowledge",
    Intent.EXTRACT_INFORMATION: "knowledge",
    Intent.SUMMARISE: "analysis",
    Intent.COMPARE_DOCUMENTS: "analysis",
    Intent.CREATE_TASK: "task",
    Intent.UPDATE_TASK: "task",
    Intent.LIST_TASKS: "task",
    Intent.SET_REMINDER: "task",
    Intent.ANALYSE_TASKS: "analysis",
    Intent.CHITCHAT_OR_OTHER: None,
}


class Entity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: EntityLabel
    text: str
    start: int = 0
    end: int = 0


class NormalisedTime(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expression: str
    iso: str | None = None
    resolved: bool = False
    note: str | None = None


class NLPAnalysis(BaseModel):
    """Output of the NLP layer (Section 5.5).

    Phase 1 fills ``intent``, ``standalone_query`` and ``source``; the
    remaining fields arrive in Phase 3. ``source`` records *which*
    implementation produced this, so an eval run can never confuse a stub's
    output with a trained model's.
    """

    intent: IntentLiteral
    intent_confidence: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    entities: list[Entity] = Field(default_factory=list)
    normalised_times: list[NormalisedTime] = Field(default_factory=list)
    standalone_query: str = ""
    unresolved_references: list[str] = Field(default_factory=list)
    ambiguity_score: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    missing_slots: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    is_multi_step: bool = False
    sub_intents: list[IntentLiteral] = Field(default_factory=list)
    source: Literal["stub", "rule", "tfidf", "llm", "finetuned", "hybrid"] = "stub"


class RoutingStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent: AgentName
    instruction: str
    reason: str = ""


class RoutingPlan(BaseModel):
    """Supervisor output. Ordered steps, one agent each."""

    model_config = ConfigDict(extra="forbid")

    steps: list[RoutingStep] = Field(default_factory=list)
    rationale: str = ""
    overrode_intent_prior: bool = False
    override_reason: str | None = None
    source: Literal["stub", "map", "llm"] = "stub"


class SupervisorDecision(BaseModel):
    """What the Supervisor is asked to produce.

    It receives the classifier's intent and confidence as a **prior**, not as
    an instruction, and may disagree -- but an override must carry a reason,
    because an unexplained override is indistinguishable from a mistake and
    the override rate is a measured signal (Section 4.2).

    ``needs_agents`` is explicit rather than inferred from an empty step list:
    "I decided no agent is needed" and "I failed to produce steps" are
    different outcomes and must not look the same in a trace.
    """

    model_config = ConfigDict(extra="forbid")

    needs_agents: bool
    steps: list[RoutingStep] = Field(default_factory=list)
    rationale: str = ""
    agrees_with_intent: bool = True
    override_reason: str | None = None


class TaskProposal(BaseModel):
    """One action the Task agent wants taken. Nothing has happened yet (D4)."""

    model_config = ConfigDict(extra="forbid")

    tool: Literal["create_task", "update_task", "list_tasks", "set_reminder"]
    title: str | None = None
    task_id: str | None = None
    due_at: str | None = Field(
        default=None,
        description="Absolute ISO timestamp, copied from the normalised time. Never computed here.",
    )
    remind_at: str | None = None
    priority: Literal["low", "medium", "high", "urgent"] | None = None
    status: Literal["open", "in_progress", "done", "cancelled"] | None = None
    notes: str | None = None
    reason: str = ""


class TaskPlan(BaseModel):
    """Task agent output: the actions it proposes, in order."""

    model_config = ConfigDict(extra="forbid")

    proposals: list[TaskProposal] = Field(default_factory=list)
    message: str = Field(default="", description="One sentence for the user about what was done.")


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_name: str
    page_number: int | None = None
    score: float = 0.0


class KnowledgeResult(BaseModel):
    """Knowledge agent output. Declines when evidence is insufficient."""

    model_config = ConfigDict(extra="forbid")

    answer_draft: str
    citations: list[Citation] = Field(default_factory=list)
    evidence_sufficient: bool = False
    insufficiency_reason: str | None = None


class AnalysisResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    findings: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)


class ClaimVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str
    supported: bool
    supporting_chunk_ids: list[uuid.UUID] = Field(default_factory=list)
    note: str | None = None


class VerificationReport(BaseModel):
    """Phase 8 fills this. ``status`` is deliberately four-valued: a report
    that was never produced must not read as a pass."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["pass", "fail", "retry", "not_run"] = "not_run"
    action_checks: list[str] = Field(default_factory=list)
    claim_verdicts: list[ClaimVerdict] = Field(default_factory=list)
    grounded: bool = False
    detail: str = ""

    #: Marker written by the read-back renderer. Kept here so the response
    #: node and the checks module cannot drift apart on the spelling.
    MISMATCH: ClassVar[str] = "MISMATCH"

    @property
    def actions_verified(self) -> bool:
        """Did every claimed state change match the stored row?

        True when there was nothing to check: a request that changed no state
        has no unverified action to withhold.
        """
        return not any(self.MISMATCH in line for line in self.action_checks)


class Phase1Analysis(BaseModel):
    """The single LLM call that stands in for the NLP layer until Phase 3.

    Named for the phase so it cannot be mistaken for the real thing, and
    shaped so its fields map straight onto :class:`NLPAnalysis`.
    """

    model_config = ConfigDict(extra="forbid")

    intent: IntentLiteral
    standalone_query: str = Field(
        description="The user's request rewritten to stand alone, for retrieval."
    )
    task_title: str | None = Field(
        default=None, description="If a task should be created, its title. Otherwise null."
    )
    reason: str = ""
