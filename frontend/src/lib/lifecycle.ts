/**
 * The nine request-lifecycle stages from the architecture spec, Section 4.4.
 *
 * This list is the source of truth for the pipeline rail. Each stage carries
 * the build phase that implements it, so the rail doubles as an honest
 * progress view: a stage with no implementation says so rather than rendering
 * an empty success state.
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
    id: "nlp",
    name: "NLP analysis",
    role: "Intent, entities, normalised times, resolved references",
    phase: 3,
    state: "planned",
  },
  {
    id: "clarify",
    name: "Ambiguity gate",
    role: "Short-circuits to a question when a required slot is missing",
    phase: 3,
    state: "planned",
  },
  {
    id: "memory-read",
    name: "Memory assembly",
    role: "Short-term window, rolling summary, long-term recall",
    phase: 5,
    state: "planned",
  },
  {
    id: "route",
    name: "Supervisor routing",
    role: "Builds the ordered plan; may override the intent prior",
    phase: 6,
    state: "planned",
  },
  {
    id: "agents",
    name: "Agent execution",
    role: "Knowledge, Task and Analysis agents run their plan steps",
    phase: 6,
    state: "planned",
  },
  {
    id: "tools",
    name: "Tool validation",
    role: "Proposals checked against schema and allowlist, then executed",
    phase: 1,
    state: "planned",
  },
  {
    id: "verify",
    name: "Verification",
    role: "Row read-back for actions, claim support for answers",
    phase: 8,
    state: "planned",
  },
  {
    id: "respond",
    name: "Response",
    role: "Grounded answer with citations and stated uncertainty",
    phase: 1,
    state: "planned",
  },
  {
    id: "persist",
    name: "Memory write & trace",
    role: "Write policy applied, full trace persisted",
    phase: 1,
    state: "planned",
  },
];
