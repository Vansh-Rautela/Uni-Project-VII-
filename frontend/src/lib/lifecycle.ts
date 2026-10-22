/**
 * The request-lifecycle stages, in execution order.
 *
 * This list is the source of truth for the pipeline rail and must stay in
 * step with backend/app/graph/build.py's STAGES.
 *
 * Note the order: short-term context is assembled *before* NLP analysis,
 * because reference resolution needs the history to resolve "it" against.
 * Long-term recall runs after, because it is keyed on the resolved standalone
 * query. See docs/DECISIONS.md #26.
 *
 * Each stage carries the phase that implemented it. The rail doubles as an
 * honest progress view: a stage with no implementation says so rather than
 * rendering an empty success state. As of phase 8 every stage is built, so
 * the rail reads 10/10 -- it is kept because the next stage added must be
 * able to show itself as unbuilt again.
 */

export type StageState = "built" | "stubbed" | "planned";

export interface Stage {
  id: string;
  name: string;
  /** What this stage contributes to the request. */
  role: string;
  phase: number;
  state: StageState;
}

export const LIFECYCLE: Stage[] = [
  {
    id: "memory-read",
    name: "Short-term context",
    role: "Loads the sliding window of recent turns",
    phase: 1,
    state: "built",
  },
  {
    id: "nlp",
    name: "NLP analysis",
    role: "Intent, entities, normalised times, resolved references",
    phase: 3,
    state: "built",
  },
  {
    id: "clarify",
    name: "Ambiguity gate",
    role: "Short-circuits to a question when a required slot is missing",
    phase: 3,
    state: "built",
  },
  {
    id: "recall",
    name: "Long-term recall",
    role: "Retrieves stored facts and preferences for this request",
    phase: 5,
    state: "built",
  },
  {
    id: "route",
    name: "Supervisor routing",
    role: "Builds the ordered plan; may override the intent prior",
    phase: 6,
    state: "built",
  },
  {
    id: "agents",
    name: "Agent execution",
    role: "Knowledge, Task and Analysis agents run their plan steps",
    phase: 6,
    state: "built",
  },
  {
    id: "tools",
    name: "Tool validation",
    role: "Proposals checked against schema and allowlist, then executed",
    phase: 1,
    state: "built",
  },
  {
    id: "verify",
    name: "Verification",
    role: "Row read-back for actions, claim support for answers",
    phase: 8,
    state: "built",
  },
  {
    id: "respond",
    name: "Response",
    role: "Grounded answer with citations, or an honest decline",
    phase: 1,
    state: "built",
  },
  {
    id: "persist",
    name: "Trace & memory write",
    role: "Full trace persisted; memory written under the write policy",
    phase: 1,
    state: "built",
  },
];
