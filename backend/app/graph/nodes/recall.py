"""Long-term memory recall.

Lifecycle role: retrieves stored facts and preferences relevant to *this*
request. It runs **after** NLP analysis because it is keyed on the resolved
standalone query -- "remind me about it" is a useless retrieval key, while
"remind me about the compliance report deadline" is not (docs/DECISIONS.md
#26).

Recall is conservative on purpose: a similarity threshold and a small top-k.
A loosely-related memory is worse than none, because it enters the prompt as
an assertion about the user that the model has no way to weigh.
"""

from __future__ import annotations

from typing import Any

from app.graph.deps import GraphDeps
from app.graph.state import AgentState, NodeFn, TraceEvent


def make_recall(deps: GraphDeps) -> NodeFn:
    async def recall(state: AgentState) -> dict[str, Any]:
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
        if deps.long_term is None:
            return {
                "trace": [
                    TraceEvent(
                        stage="recall",
                        status="stub",
                        summary="no memory store configured",
                    )
                ]
            }

        memory = deps.settings.memory
        analysis = state.nlp_analysis
        query = (analysis.standalone_query if analysis else "") or state.raw_input
        result = await deps.long_term.recall(
            deps.user_id,
            query,
            top_k=memory.long_term_top_k,
            min_similarity=memory.long_term_min_similarity,
        )
        below = result.considered - len(result.memories)
        return {
            "retrieved_long_term_memories": [m.content for m in result.memories],
            "trace": [
                TraceEvent(
                    stage="recall",
                    status="ok",
                    summary=(
                        f"{len(result.memories)} memor(ies) recalled"
                        + (
                            f", {below} below the {memory.long_term_min_similarity:.2f} threshold"
                            if below
                            else ""
                        )
                    ),
                    latency_ms=result.latency_ms,
                    detail={
                        "query": query,
                        "memories": [
                            {
                                "content": m.content,
                                "type": m.mem_type,
                                "similarity": round(m.similarity, 4),
                            }
                            for m in result.memories
                        ],
                    },
                )
            ],
        }

    return recall
