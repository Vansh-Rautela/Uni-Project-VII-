"""Tool input and output contracts.

Lifecycle role: the authoritative shape of every action the system can take.
The LLM is *shown* these schemas and may propose a call; this module is what
decides whether the proposal is admissible (D4).

Two rules hold for every input model here:

* ``extra="forbid"`` -- an unknown field is a rejected proposal, not a
  silently dropped one. A model inventing ``user_id`` or ``force`` must fail
  loudly.
* **No identity fields.** No input schema has a ``user_id``. Ownership comes
  from the verified token in the executor, so a model cannot ask to act as
  someone else (Section 8).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolName(StrEnum):
    CREATE_TASK = "create_task"
    UPDATE_TASK = "update_task"
    LIST_TASKS = "list_tasks"
    SET_REMINDER = "set_reminder"
    SEARCH_DOCUMENTS = "search_documents"
    COMPARE_DOCUMENTS = "compare_documents"
    TASK_STATS = "task_stats"


#: Tools that change state. These require an idempotency key and are the only
#: ones action verification reads back (Section 9).
STATE_CHANGING: frozenset[ToolName] = frozenset(
    {ToolName.CREATE_TASK, ToolName.UPDATE_TASK, ToolName.SET_REMINDER}
)

TaskStatus = Literal["open", "in_progress", "done", "cancelled"]
TaskPriority = Literal["low", "medium", "high", "urgent"]


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ToolOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- create_task ---------------------------------------------------------


class CreateTaskInput(ToolInput):
    title: Annotated[str, Field(min_length=1, max_length=500)]
    due_at: datetime | None = Field(
        default=None,
        description=(
            "Absolute timestamp. Never compute this from a phrase like "
            "'next Friday'; the temporal normaliser produces it."
        ),
    )
    priority: TaskPriority = "medium"
    notes: Annotated[str | None, Field(max_length=4000)] = None
    source_document_id: uuid.UUID | None = None
    source_chunk_id: uuid.UUID | None = None


class TaskOutput(ToolOutput):
    task_id: uuid.UUID
    title: str
    status: TaskStatus
    priority: TaskPriority
    due_at: datetime | None = None
    notes: str | None = None
    source_document_id: uuid.UUID | None = None
    source_chunk_id: uuid.UUID | None = None


# --- update_task ---------------------------------------------------------


class UpdateTaskInput(ToolInput):
    task_id: uuid.UUID
    title: Annotated[str | None, Field(min_length=1, max_length=500)] = None
    status: TaskStatus | None = None
    priority: TaskPriority | None = None
    due_at: datetime | None = None
    notes: Annotated[str | None, Field(max_length=4000)] = None


# --- list_tasks ----------------------------------------------------------


class ListTasksInput(ToolInput):
    status: TaskStatus | None = None
    due_before: datetime | None = None
    limit: Annotated[int, Field(ge=1, le=100)] = 20


class ListTasksOutput(ToolOutput):
    tasks: list[TaskOutput]
    count: int


# --- set_reminder --------------------------------------------------------


class SetReminderInput(ToolInput):
    task_id: uuid.UUID
    remind_at: datetime


class ReminderOutput(ToolOutput):
    reminder_id: uuid.UUID
    task_id: uuid.UUID
    remind_at: datetime


# --- search_documents ----------------------------------------------------


class SearchDocumentsInput(ToolInput):
    query: Annotated[str, Field(min_length=1, max_length=1000)]
    document_ids: list[uuid.UUID] | None = None
    k: Annotated[int, Field(ge=1, le=20)] = 6


class ChunkCitation(ToolOutput):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_name: str
    page_number: int | None
    section_heading: str | None
    score: float
    text: str


class SearchDocumentsOutput(ToolOutput):
    query: str
    chunks: list[ChunkCitation]
    evidence_sufficient: bool
    reason: str


# --- compare_documents / task_stats (phase 7) ----------------------------


class CompareDocumentsInput(ToolInput):
    doc_a: uuid.UUID
    doc_b: uuid.UUID
    aspect: Annotated[str | None, Field(max_length=200)] = None


class TaskStatsInput(ToolInput):
    metric: Literal["count_by_status", "count_by_priority", "overdue_count", "due_this_week"]
    status: TaskStatus | None = None


class DocumentExcerpt(ToolOutput):
    document_id: uuid.UUID
    document_name: str
    passages: list[ChunkCitation]


class CompareDocumentsOutput(ToolOutput):
    """Aligned evidence from two documents.

    The tool retrieves; it does not decide what the difference *is*. That
    judgement is the Analysis agent's, made from these passages, so a
    comparison is always traceable to the text it was drawn from.
    """

    aspect: str
    left: DocumentExcerpt
    right: DocumentExcerpt
    evidence_sufficient: bool
    reason: str


class TaskStatsOutput(ToolOutput):
    """A deterministic aggregate. No model computes these numbers."""

    metric: str
    buckets: dict[str, int]
    total: int
    as_of: datetime


INPUT_SCHEMAS: dict[ToolName, type[ToolInput]] = {
    ToolName.CREATE_TASK: CreateTaskInput,
    ToolName.UPDATE_TASK: UpdateTaskInput,
    ToolName.LIST_TASKS: ListTasksInput,
    ToolName.SET_REMINDER: SetReminderInput,
    ToolName.SEARCH_DOCUMENTS: SearchDocumentsInput,
    ToolName.COMPARE_DOCUMENTS: CompareDocumentsInput,
    ToolName.TASK_STATS: TaskStatsInput,
}

DESCRIPTIONS: dict[ToolName, str] = {
    ToolName.CREATE_TASK: (
        "Create a task for the user. Use for any new to-do, action item or deadline."
    ),
    ToolName.UPDATE_TASK: "Change fields on an existing task the user already has.",
    ToolName.LIST_TASKS: "Read the user's tasks, optionally filtered by status or due date.",
    ToolName.SET_REMINDER: "Attach a reminder to an existing task at an absolute time.",
    ToolName.SEARCH_DOCUMENTS: (
        "Search the user's uploaded documents and return matching passages with citations."
    ),
    ToolName.COMPARE_DOCUMENTS: "Retrieve aligned sections from two documents for comparison.",
    ToolName.TASK_STATS: "Compute a fixed aggregate over the user's tasks.",
}


class ToolProposal(BaseModel):
    """What an agent asked to do. Nothing has happened yet."""

    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = None
    agent: str = "unknown"


class ValidationFailure(StrEnum):
    """Why a proposal was rejected. Enumerated so the harness can count them."""

    UNKNOWN_TOOL = "unknown_tool"
    NOT_ALLOWED = "not_allowed_for_agent"
    NOT_IMPLEMENTED = "not_implemented_yet"
    SCHEMA_INVALID = "schema_invalid"
    IDENTITY_FIELD = "identity_field_in_proposal"
    MISSING_IDEMPOTENCY_KEY = "missing_idempotency_key"


class ToolResult(BaseModel):
    """What actually happened, including when nothing did."""

    tool: str
    agent: str
    ok: bool
    output: dict[str, Any] | None = None
    error: str | None = None
    failure: ValidationFailure | None = None
    audit_id: uuid.UUID | None = None
    idempotent_replay: bool = False
    latency_ms: float = 0.0
