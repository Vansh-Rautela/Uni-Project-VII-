"""Long-term memory recall.

Lifecycle role: retrieves stored facts and preferences relevant to *this*
request. It runs **after** NLP analysis because it is keyed on the resolved
standalone query -- "remind me about it" is not a useful retrieval key, while
"remind me about the compliance report deadline" is.

**Phase 5 implements this.** Until then the node records that it did nothing.
"""

from __future__ import annotations

from typing import Any

from app.graph.deps import GraphDeps
from app.graph.state import AgentState, NodeFn, TraceEvent


def make_recall(deps: GraphDeps) -> NodeFn:
    async def recall(state: AgentState) -> dict[str, Any]:  # noqa: ARG001
        if not deps.settings.ablation.long_term_memory:
            return {
                "retrieved_long_term_memories": [],
                "trace": [
                    TraceEvent(
                        stage="recall",
                        status="skipped",
                        summary="long-term memory disabled (ablation)",
                    )
                ],
            }
        return {
            "trace": [
                TraceEvent(
                    stage="recall",
                    status="stub",
                    summary="long-term memory recall arrives in phase 5",
                )
            ]
        }

    return recall
