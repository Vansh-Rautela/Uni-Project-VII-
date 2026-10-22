"""Wire the nine lifecycle stages into a LangGraph.

Lifecycle role: the shape of Section 4.4, built in full from Phase 1 with
stub nodes where implementations do not exist yet. Later phases replace a
node; the wiring and the trace shape do not move (docs/DECISIONS.md #17).

The one conditional edge already present is the ambiguity gate's
short-circuit to the response: it does not fire until Phase 3, but the edge
exists so adding the detector is a node change rather than a graph change.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.graph.deps import GraphDeps
from app.graph.nodes.agents import make_run_agents
from app.graph.nodes.memory import make_assemble_memory
from app.graph.nodes.recall import make_recall
from app.graph.nodes.respond import make_persist, make_respond
from app.graph.nodes.route import make_route
from app.graph.nodes.understand import make_ambiguity_gate, make_understand
from app.graph.nodes.verify import make_verify
from app.graph.state import AgentState, NodeFn

#: Stage ids in lifecycle order. Must match frontend/src/lib/lifecycle.ts.
STAGES = (
    "memory-read",
    "nlp",
    "clarify",
    "recall",
    "route",
    "agents",
    "tools",
    "verify",
    "respond",
    "persist",
)


def _after_verification(state: AgentState) -> str:
    """Send a failed state change back to the agents, at most twice.

    The retry is safe because the idempotency key is derived from the request
    and the step index: a step that already succeeded replays its stored
    result instead of acting again (DECISIONS #85).
    """
    report = state.verification_report
    return "agents" if report is not None and report.status == "retry" else "respond"


def _after_ambiguity_gate(state: AgentState) -> str:
    """Short-circuit to the response when the request is too ambiguous."""
    return "respond" if state.clarification_question else "recall"


def build_graph(deps: GraphDeps) -> CompiledStateGraph[AgentState]:
    graph = StateGraph(AgentState)

    # Tool validation and execution happen inside the agent step and are
    # traced under their own "tools" stage, so there is no separate node.
    nodes: list[tuple[str, NodeFn]] = [
        ("memory-read", make_assemble_memory(deps)),
        ("nlp", make_understand(deps)),
        ("clarify", make_ambiguity_gate(deps)),
        ("recall", make_recall(deps)),
        ("route", make_route(deps)),
        ("agents", make_run_agents(deps)),
        ("verify", make_verify(deps)),
        ("respond", make_respond(deps)),
        ("persist", make_persist(deps)),
    ]
    for name, node in nodes:
        # LangGraph's add_node overloads do not admit a plain async callable
        # alias, though it is exactly what it accepts at runtime.
        graph.add_node(name, node)  # type: ignore[call-overload]

    graph.add_edge(START, "memory-read")
    graph.add_edge("memory-read", "nlp")
    graph.add_edge("nlp", "clarify")
    graph.add_conditional_edges(
        "clarify", _after_ambiguity_gate, {"recall": "recall", "respond": "respond"}
    )
    graph.add_edge("recall", "route")
    graph.add_edge("route", "agents")
    graph.add_edge("agents", "verify")
    graph.add_conditional_edges(
        "verify",
        _after_verification,
        {"agents": "agents", "respond": "respond"},
    )
    graph.add_edge("respond", "persist")
    graph.add_edge("persist", END)

    return graph.compile()


async def run_graph(deps: GraphDeps, state: AgentState) -> AgentState:
    """Run one request through the lifecycle and return the final state."""
    raw = await build_graph(deps).ainvoke(state)
    return AgentState.model_validate(raw)
