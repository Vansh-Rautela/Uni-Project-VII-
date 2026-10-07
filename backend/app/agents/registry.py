"""Builds the five agents, each on its own model.

Lifecycle role: the one place agents are constructed, so "every agent has its
own model" is a property of construction rather than a convention each call
site has to remember.

Each agent resolves ``LLM_<name>`` from config, falling back to
``LLM_DEFAULT``. A deployment can put the Supervisor on a frontier model and
leave the rest local; nothing else in the codebase has to know.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.agents.analysis import AnalysisAgent
from app.agents.base import Agent
from app.agents.knowledge import KnowledgeAgent
from app.agents.supervisor import SupervisorAgent
from app.agents.task import TaskAgent
from app.agents.verification import VerificationAgent
from app.core.llm.registry import LLMRegistry

AGENT_CLASSES: dict[str, type[Agent]] = {
    "supervisor": SupervisorAgent,
    "knowledge": KnowledgeAgent,
    "task": TaskAgent,
    "analysis": AnalysisAgent,
    "verification": VerificationAgent,
}


@dataclass
class AgentTeam:
    supervisor: SupervisorAgent
    knowledge: KnowledgeAgent
    task: TaskAgent
    analysis: AnalysisAgent
    verification: VerificationAgent

    def by_name(self, name: str) -> Agent[Any] | None:
        members: dict[str, Agent[Any]] = {
            "supervisor": self.supervisor,
            "knowledge": self.knowledge,
            "task": self.task,
            "analysis": self.analysis,
            "verification": self.verification,
        }
        return members.get(name)

    def models(self) -> dict[str, str]:
        """Which model each agent is actually on. Recorded in the trace, so a
        run's per-agent routing is recoverable from its own record."""
        names = ("supervisor", "knowledge", "task", "analysis", "verification")
        return {
            name: client.name
            for name in names
            if (agent := self.by_name(name)) is not None
            and (client := agent.model_client()) is not None
        }


def build_team(registry: LLMRegistry) -> AgentTeam:
    return AgentTeam(
        supervisor=SupervisorAgent(registry.for_agent("supervisor")),
        knowledge=KnowledgeAgent(registry.for_agent("knowledge")),
        task=TaskAgent(registry.for_agent("task")),
        analysis=AnalysisAgent(registry.for_agent("analysis")),
        verification=VerificationAgent(registry.for_agent("verification")),
    )
