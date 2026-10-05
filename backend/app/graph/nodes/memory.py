"""Short-term context assembly.

Lifecycle role: loads the sliding window of recent turns.

It runs **before** NLP analysis, not after. The specification's lifecycle
lists memory assembly as step 3 and NLP as step 1, but reference resolution is
part of the NLP layer and resolves pronouns "using short-term memory" -- so
the specification's own worked example ("the report is due on the 14th" ...
"create a reminder for it") cannot work in the listed order. Long-term recall
genuinely does belong after NLP, because it is keyed on the resolved
standalone query; it lives in ``recall.py`` (docs/DECISIONS.md #26).

**Partially built.** The sliding window is real from Phase 1 -- it is what
makes a follow-up turn work at all. The rolling summary and salient-entity
tracking are Phase 5.
"""

from __future__ import annotations

import time
from typing import Any

from app.graph.deps import GraphDeps
from app.graph.state import AgentState, NodeFn, TraceEvent


def make_assemble_memory(deps: GraphDeps) -> NodeFn:
    async def assemble_memory(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        ablation = deps.settings.ablation

        if not ablation.short_term_context:
            return {
                "short_term_context": [],
                "trace": [
                    TraceEvent(
                        stage="memory-read",
                        status="skipped",
                        summary="short-term context disabled (ablation)",
                    )
                ],
            }

        memory = deps.settings.memory
        # Fetch beyond the window so there is something to summarise: the
        # summary exists for the turns that have fallen out of it.
        history = await deps.messages.recent(
            deps.user_id, state.session_id, limit=memory.short_term_window_turns * 6
        )

        if deps.short_term is None:
            context = [
                {"role": m.role, "content": m.content}
                for m in history[-memory.short_term_window_turns :]
                if not (m.role == "user" and m.content == state.raw_input)
            ]
            return {
                "short_term_context": context,
                "trace": [
                    TraceEvent(
                        stage="memory-read",
                        status="stub",
                        summary=f"{len(context)} turn(s); no summariser configured",
                        latency_ms=(time.perf_counter() - started) * 1000,
                    )
                ],
            }

        assembled = await deps.short_term.assemble(
            session=deps.session_row,
            history=history,
            current_input=state.raw_input,
            summariser=deps.memory_llm,
        )
        salient = (
            (deps.session_row.salient_entities or {}).get("entities", [])
            if deps.session_row
            else []
        )
        summary_note = (
            f", summary covers {assembled.summarised_turns} earlier turn(s)"
            if assembled.summary
            else ""
        )
        return {
            "short_term_context": assembled.turns,
            "rolling_summary": assembled.summary,
            "salient_entities": salient,
            "trace": [
                TraceEvent(
                    stage="memory-read",
                    status="ok",
                    summary=(
                        f"{len(assembled.turns)} turn(s) in window, "
                        f"{len(salient)} salient entit(ies){summary_note}"
                    ),
                    latency_ms=assembled.latency_ms,
                    detail={
                        "window_turns": memory.short_term_window_turns,
                        "summary": assembled.summary,
                        "summarised_turns": assembled.summarised_turns,
                        "salient": salient,
                    },
                )
            ],
        }

    return assemble_memory
