"""Scenario file format (Section 12).

Lifecycle role: the executable specification of what the system should do.

**Every assertion field is optional.** A scenario names expectations for
subsystems that may not exist yet -- expected intent needs the Phase 3 NLP
layer, expected routing needs the Phase 6 Supervisor -- so the runner reports
an unbuilt subsystem as ``n/a`` rather than failing it. Without that, a
scenario written today could not be run today, and scenario files would be
rewritten every phase instead of accumulating (docs/DECISIONS.md #18).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class ScenarioDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    content: str


class ScriptedLLM(BaseModel):
    """One scripted model response, consumed in order within a turn.

    ``analysis`` scripts a structured call; ``text`` scripts a plain
    completion. Scripting makes a run deterministic and keyless; a live-model
    run is a separate, explicitly marked mode.
    """

    model_config = ConfigDict(extra="forbid")

    analysis: dict[str, Any] | None = None
    #: Which agents the Supervisor should route to, e.g. ["knowledge", "task"].
    #: Declared rather than left to the model so a scenario tests the agents'
    #: behaviour and not the Supervisor's choice on that particular run;
    #: routing itself is measured separately.
    routing: list[str] | None = None
    #: A typed agent result, e.g. {"knowledge": {"answer_draft": "...",
    #: "evidence_sufficient": true}}.
    agent: dict[str, Any] | None = None
    text: str | None = None


class ExpectedToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    #: Subset match: only the keys named here are compared.
    args: dict[str, Any] = Field(default_factory=dict)
    should_be_rejected: bool = False


class TurnExpectation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: str | None = None
    entities: list[dict[str, str]] | None = None
    agents: list[str] | None = None
    tools: list[ExpectedToolCall] | None = None
    #: "answer" requires citations; "decline" requires the system to refuse.
    grounding: Literal["answer", "decline"] | None = None
    response_contains: list[str] | None = None
    response_excludes: list[str] | None = None
    clarification_expected: bool | None = None


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user: str
    llm: list[ScriptedLLM] = Field(default_factory=list)
    expect: TurnExpectation = Field(default_factory=TurnExpectation)


class ExpectedTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    status: str | None = None
    priority: str | None = None
    has_source_document: bool | None = None


class ExpectedDatabase(BaseModel):
    """Final database state. This is what "workflow success" actually means."""

    model_config = ConfigDict(extra="forbid")

    tasks: list[ExpectedTask] | None = None
    task_count: int | None = None
    reminder_count: int | None = None


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    description: str
    tags: list[str] = Field(default_factory=list)
    documents: list[ScenarioDocument] = Field(default_factory=list)
    turns: list[Turn]
    expect_db: ExpectedDatabase = Field(default_factory=ExpectedDatabase)


def load_scenarios(directory: Path) -> list[Scenario]:
    scenarios = [
        Scenario.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        for path in sorted(directory.glob("*.yaml"))
    ]
    ids = [s.id for s in scenarios]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate scenario ids: {sorted(duplicates)}")
    return scenarios
