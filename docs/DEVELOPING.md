# Developing

How the codebase is organised, how to extend it without breaking its
invariants, and what the recurring words mean. For running an instance see
[OPERATIONS.md](OPERATIONS.md); for why things are the way they are see
[DECISIONS.md](DECISIONS.md), which is the primary record — this file is a map,
not a rationale.

---

## 1. The shape of a request

Everything is one LangGraph pass, and the node order is the whole design:

```
understand → recall → route → agents → verify → respond
```

| Node | File | Does |
| --- | --- | --- |
| `understand` | `graph/nodes/understand.py` | Intent + entities (DistilBERT), reference resolution, temporal normalisation |
| `recall` | `graph/nodes/recall.py` | Short-term summary and salient entities; long-term memory retrieval |
| `route` | `graph/nodes/route.py` | Supervisor produces a routing plan; empty plans are overridden from the intent map |
| `agents` | `graph/nodes/agents.py` | Runs the routed agents; collects tool proposals; executes them through the validator |
| `verify` | `graph/nodes/verify.py` | Action read-back, citation validity, lexical claim support |
| `respond` | `graph/nodes/respond.py` | Composes the reply, or explains why nothing ran |
| `memory` | `graph/nodes/memory.py` | Write-policy pass over the turn |

State is `AgentState` in `graph/`. Adding a field there is cheap; adding a
node is a decision worth recording.

---

## 2. Layout

```
backend/app/
  core/          config, logging, LLMClient (4 providers + fake), Embedder, security
  api/           routers, auth, schemas
  nlp/           inference wrappers, normaliser, resolver, ambiguity
  memory/        short-term, long-term, write policy
  rag/           ingestion, chunking, retrieval, sufficiency
  agents/        supervisor, knowledge, task, analysis, verification
  tools/         schemas, registry, validator, executor, audit
  verification/  action read-back and grounding checkers
  graph/         LangGraph wiring, AgentState, nodes/
  db/            models, repositories
backend/tests/   one module per subsystem, named after behaviour
worker/          reminder scheduler (separate process, SKIP LOCKED)
nlp/             dataset generation, training, baselines, DATASET_CARD.md
eval/            scenarios/, metrics, runner, ablation_study, report_card, results/
frontend/        React 19 + Vite + TypeScript console
docs/            the documents listed in the README
```

Two directories are named `nlp` and they are different: `backend/app/nlp/` is
**inference at request time**; the top-level `nlp/` is **dataset generation,
training and evaluation**, which never runs in a request. The trained
artifacts are the only thing that crosses between them.

---

## 3. The invariants

Break any of these and the design stops meaning anything. Each is enforced by
code and covered by a test; see [SECURITY.md](SECURITY.md) for what enforces
what.

1. **`user_id` comes from the verified token. Never from input.** Not a body,
   not a query string, not a tool argument.
2. **Every database effect goes through the tool executor.** This is why there
   is no `POST /tasks` — a second path to the same table would make the audit
   log incomplete.
3. **A model proposes; code disposes.** Model output reaches an effect only
   after Pydantic validation and an allowlist check.
4. **No date arithmetic in a prompt.** A deterministic normaliser does it.
5. **Every state-changing tool call carries an idempotency key.**
6. **Rejections are recorded**, not dropped.

---

## 4. Adding things

### A tool

1. `tools/schemas.py` — an input model (`ToolInput`, so `extra="forbid"`) and
   an output model; add to `ToolName`, `INPUT_SCHEMAS` and `DESCRIPTIONS`. If
   it changes state, add it to `STATE_CHANGING`, which is what makes an
   idempotency key mandatory.
2. `tools/registry.py` — add it to the allowlist of each agent that may call
   it, and nowhere else. An agent is never shown a tool outside its allowlist.
3. `tools/executor.py` — a handler in the dispatch table. It receives a
   validated input model and returns a dict. Filter by `user_id`; it is a
   parameter the executor supplies, never one the proposal carries.
4. A test in `test_tools.py` for the happy path, for ownership, and — if it
   changes state — for the retry.
5. A scenario in `eval/scenarios/` if it changes what the system can do for a
   user, not just how.

Fields named `user_id`, `owner_id`, `user` or `account_id` are rejected by
`IDENTITY_FIELDS` before execution. Do not add one to a schema; the rejection
is the point.

### An agent

1. A class in `agents/`, subclassing the base in `agents/base.py` — which
   gives you prompt assembly, structured-output enforcement and the
   untrusted-data wrapper for retrieved passages.
2. An allowlist entry in `tools/registry.py`. Default to the empty set and add
   only what it demonstrably needs.
3. Wire it into `graph/nodes/agents.py` and into the Supervisor's routing
   vocabulary.
4. If it reads documents, its prompt must carry the untrusted-data
   instruction, and the passages must go through the base wrapper rather than
   being interpolated into the prompt directly.

### A scenario

A YAML file in `eval/scenarios/`, numbered. The format is documented in
`eval/scenario.py`, and the important property is that **every assertion field
is optional** — a scenario may name expectations for a subsystem that does not
exist yet, and the runner reports `n/a` instead of failing. That is what let
scenarios accumulate across phases rather than being rewritten each time
(DECISIONS #18).

Scripted model responses (`ScriptedLLM`) make a run deterministic and keyless.
Because answer drafting is scripted, a scenario is a good instrument for
routing, tool validation and refusal behaviour, and a **poor** instrument for
answer quality — which is measured by the retrieval, memory and verification
harnesses instead.

The same suite runs unscripted against a real provider with `make eval-live`
(`--live`, optionally `--model provider:model`). It writes to
`eval/results/live.*` rather than `latest.*`, because the scripted run is what
gates a commit and a live result is one provider on one day. Its value is the
latency column: `make eval` measures system overhead, the live run measures
the real wait, and the difference is inference. The ablation study is explicit about which evaluation is
the right instrument for each component; do not read "11/11 under every
ablation" as evidence a component does not matter.

### A migration

```bash
make migration m="what changed"   # autogenerate
# read the generated file — autogenerate is a draft, not an answer
make migrate
```

Autogenerate does not reliably produce vector or HNSW index operations; check
them by hand. Changing `EMBEDDING_DIM` is a migration **plus a full
re-ingest**, not a configuration change.

### A frontend view

`frontend/src/` — components in `components/`, API access in `lib/api.ts`,
tokens in the stylesheet. Two things that have bitten before:

- **Use the real token names.** `--s-1`…`--s-7`, `--radius`, `--radius-sm`,
  `--radius-lg`. A misspelt custom property resolves to nothing and renders as
  zero, silently.
- **Scope class names.** `.stage` was reused across two components with
  different layouts and the labels landed on top of the summaries. Prefix them.

---

## 5. Conventions

**Tests are named after the behaviour they pin**, in prose:
`test_one_user_cannot_read_another_users_documents`, not `test_perms_2`. A
test name is the specification a reader meets first.

**Comments say why, not what.** The code says what. Where a choice looks
strange, the comment names the alternative that was rejected, and
`docs/DECISIONS.md` carries the full reason with a number.

**Unfavourable results stay in.** Fine-tuning loses to the keyword baseline on
2 of 5 seeds; hybrid search gave no measurable gain; the sufficiency judge
costs roughly 1 answerable question in 5; long-term memory recall is 0.111.
These are in the report because deleting them would make every other number
unverifiable.

**Decisions are numbered and append-only.** Add to `DECISIONS.md`; do not
rewrite an entry that turned out wrong — add the one that supersedes it.

---

## 6. Quality gates

```bash
make check        # lint + typecheck + test — what CI runs
make test         # pytest, no API key, no network
make test-all     # also the live-LLM smoke tests (needs credentials)
make lint         # ruff
make format       # ruff format
make typecheck    # mypy
```

Frontend: `oxlint` and `tsc --noEmit`.

### Markers

| Marker | Means |
| --- | --- |
| `needs_db` | Requires the userspace cluster. Skipped if it is down. |
| `needs_ml` | Requires the optional `[ml]` extra. |
| `live_llm` | Hits a real hosted provider. **Deselected by default.** |

A healthy run is **362 passed, 1 skipped**. 84 of those carry `needs_db`, so
if a run reports roughly 80 skips the database is down and nothing is broken —
`make db-start`. This is the single most common false alarm in this project.

The default test configuration uses `FakeLLM` and the hashing embedder, so
`make test` needs no key and no network. That is deliberate: a test suite that
cannot run offline does not run.

---

## 7. Glossary

| Term | Meaning here |
| --- | --- |
| **Ablation** | A configuration with one component disabled, to measure what it contributes. `ABLATION__*` env vars; defaults are the full system. |
| **Allowlist** | The set of tools an agent may call, in `tools/registry.py`. Checked by the executor on every call. |
| **Chunk** | A passage of an ingested document with its page number, section heading and 384-d embedding. The unit of retrieval and of citation. |
| **Grounding** | Whether a claim in an answer is supported by a passage that retrieval actually returned. Checked lexically, with a declared overlap floor. |
| **Idempotency key** | `{request_id}:{tool}:{index}`, unique per user. A replay returns the stored result instead of acting again. |
| **Intent** | One of the fixed labels the DistilBERT sequence classifier predicts; drives the deterministic routing fallback. |
| **Proposal** | A model's request to call a tool, before validation. A proposal is not a call. |
| **Read-back** | After an action, re-reading the stored row to confirm it says what the response is about to claim. |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2`, applied to fused candidates. Where the measured retrieval gain actually came from — not from K. |
| **RRF** | Reciprocal Rank Fusion, combining the vector and full-text candidate lists. |
| **Routing plan** | The Supervisor's list of agents to run, with a reason. An empty plan without a reason is overridden from the intent map (DECISIONS #88). |
| **Scenario** | A YAML end-to-end specification in `eval/scenarios/`, run by `make eval`. |
| **Sufficiency** | The two-signal check — a 0.55 similarity floor plus an LLM judgement — that decides whether to answer or decline. |
| **Trace** | The per-request record of every stage, with timings, scores, proposals and the verification report. `GET /traces/{request_id}`. |
| **Untrusted data** | Retrieved document text. Wrapped, quoted and never treated as instruction. See [SECURITY.md](SECURITY.md) §3. |
| **Write policy** | The deterministic filter deciding what reaches long-term memory. Not the model's discretion. |
