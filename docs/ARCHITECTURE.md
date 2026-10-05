# Architecture

> **Status: Phase 0 of 10.** This document describes the intended architecture
> and marks, per layer, what is actually implemented. Anything marked
> *planned* does not exist yet. Nothing here claims a capability the code does
> not have.

## The request lifecycle

Every meaningful request follows nine stages:

```
natural language
      │
  1 ──┤ NLP analysis ............. intent, entities, times, references   (planned, phase 3)
  2 ──┤ Ambiguity gate ........... short-circuit to a question           (planned, phase 3)
  3 ──┤ Memory assembly .......... window + summary + long-term recall   (planned, phase 5)
  4 ──┤ Supervisor routing ....... ordered plan, agent per step          (planned, phase 6)
  5 ──┤ Agent execution .......... Knowledge / Task / Analysis           (planned, phase 6)
  6 ──┤ Tool validation ......... schema + allowlist, then execute       (planned, phase 1/7)
  7 ──┤ Verification ............. row read-back, claim support          (planned, phase 8)
  8 ──┤ Response ................. grounded answer with citations        (planned, phase 1)
  9 ──┤ Memory write + trace ..... write policy, persist trace           (planned, phase 1/5)
      │
   response
```

The frontend's right-hand rail renders exactly this list, which is why
`frontend/src/lib/lifecycle.ts` and this section must stay in step.

## Layer separation

The hard line in this system is between **deterministic application logic**
and the **LLM-driven planning layer**. Data access, tool execution, retrieval
mechanics and action verification are ordinary Python that behaves the same
on every run. Intent analysis, routing, drafting and grounding judgement are
LLM calls. Crossing that line always goes through a typed contract.

| Layer | Module | Status |
|---|---|---|
| Configuration | `app/core/config.py` | **built** |
| Logging / request correlation | `app/core/logging.py` | **built** |
| LLM abstraction (4 providers + fake) | `app/core/llm/` | **built** |
| Embeddings | `app/core/embedder.py` | **built** |
| Data model (11 tables) | `app/db/models.py` | **built** |
| Health reporting | `app/api/health.py` | **built** |
| Reminder delivery | `worker/main.py` | **built** |
| NLP understanding | `app/nlp/` | planned — phase 3 |
| Conversational memory | `app/memory/` | planned — phase 5 |
| Knowledge / RAG | `app/rag/` | planned — phase 4 |
| Agents | `app/agents/` | planned — phase 6 |
| Tools | `app/tools/` | planned — phase 1, 7 |
| Verification | `app/verification/` | planned — phase 8 |
| Graph wiring | `app/graph/` | planned — phase 1 |

## The LLM boundary

`app/core/llm/` is the only part of the codebase that knows a model provider
exists. Everything above it — agents, the NLP few-shot baseline, the memory
extractor, the grounding judge — talks to `BaseLLMClient` and nothing else.

Four providers are supported, and they are **not** equally capable at the two
things the agent design depends on: typed contracts and tool proposals. Each
adapter therefore declares an enforcement tier, and every response records
which tier it actually used:

| Tier | Mechanism | Providers |
|---|---|---|
| `native_strict` | decoding constrained to the schema | Anthropic `output_config.format`, Gemini `response_json_schema` |
| `native_json` | valid JSON guaranteed, adherence best-effort | Groq `response_format`, Ollama `format` |
| `prompted` | schema in the prompt; validate and repair | fallback |

Two measured consequences shape every agent contract (see DECISIONS #7, #8):

* **Enums are enforced.** A `Literal` field compiles into the decoding
  grammar, so a 7B local model picks a real agent name instead of inventing
  one. Closed-value fields are therefore never bare `str`.
* **Numeric bounds are not.** `ge`/`le` cannot be expressed in the grammar, so
  they rely on Pydantic validation plus one bounded repair retry. On
  exhaustion the call raises `ContractViolationError` carrying the offending
  payload — never a silent default.

Per-agent routing uses `provider:model` strings resolved by `LLMRegistry`, so
one agent can run on a hosted frontier model while another runs locally.

## Data

One PostgreSQL database holds relational data, both embedding columns and the
audit record. Two invariants hold across the schema and are asserted by tests
in `backend/tests/test_db_schema.py`:

* **Per-user isolation.** Every user-owned row carries `user_id`. The three
  tables without it are `users` (it *is* the user), `eval_runs` (a harness
  artifact) and `alembic_version`. `user_id` always comes from the verified
  auth token, never from model output.
* **Auditability.** `tool_audit_log` records proposals *and* their validation
  outcomes, including rejected ones — a validator blocking a bad call is a
  result worth measuring. `traces` holds the full config snapshot, so any
  reported number maps back to the configuration that produced it.

The database runs in userspace on port 5433 with pgvector compiled into
`.pgext/`; see DECISIONS #3 for why, and `scripts/db.sh` for how.

## Evaluation

`eval/` is the harness (built from Phase 1). Ablations are driven entirely by
`AblationFlags` in `app/core/config.py`, whose defaults *are* the full system
— so an ablation is fully described by its diff from the defaults, and
`diff_from_full()` produces that diff for the run record.
