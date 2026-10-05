# Decisions

Every decision that shapes the code, with a one-line reason. Locked decisions
(D1–D9) come from the project specification. Numbered decisions below them
were made during the build; each records *why*, so a later phase can
relitigate on evidence rather than on memory.

---

## Locked (from the specification)

| # | Decision | Reason |
|---|---|---|
| D1 | Anchor use case is the **document + task assistant** only. Research/data-analysis/workflow-automation use cases are not built. | One flow that exercises NLP, RAG, memory, tool calling and verification together beats four shallow ones. |
| D2 | Five **real, separate agents** (Supervisor, Knowledge, Task, Analysis, Verification), each with its own prompt, tool allowlist, typed contract, state slice and per-agent model. | A "multi-agent system" where one prompt plays five roles cannot be evaluated for routing accuracy or allowlist enforcement. |
| D3 | **NLP is a measured component**, not "ask the LLM for JSON": labelled dataset, classical + transformer baselines, fine-tuned intent and entity models, deterministic temporal normalisation, reference resolution, ambiguity detection. | It is an NLP course project; the NLP layer must carry its own evidence. |
| D4 | Tools are **few, deterministic, auditable**. The LLM only *proposes*; a validator checks schema and permissions; deterministic Python executes. | Keeps the blast radius of a bad generation at zero and makes every action auditable. |
| D5 | **One datastore**: PostgreSQL + pgvector for relational data, embeddings and full-text search. No FAISS. | Two stores means two consistency stories for no gain at this scale. |
| D6 | **Verification is split**: action verification is deterministic (read the row back); grounding verification checks claim support. Never use an LLM for what a query can settle. | A database question deserves a database answer. |
| D7 | **Controlled long-term memory**: explicit write policy, provenance, user-viewable and deletable. | Unbounded memory writes are both a correctness and a privacy problem. |
| D8 | **Evaluation harness from day one**; every later phase adds scenarios and metrics; the final phase runs ablations. | Metrics bolted on at the end measure whatever happens to be easy to measure. |
| D9 | Python 3.11+, FastAPI, LangGraph, Pydantic v2, PostgreSQL 16 + pgvector, React (Vite + TS), Docker Compose. | Specified. See #1 and #3 for the two places reality differed. |

---

## Build decisions

### Environment

**#1 — No Docker. The project runs directly on the host.**
Requested by the project owner. Supersedes D9's Docker Compose. `make up`
starts the database, API and frontend as host processes with a single
Ctrl-C teardown (`scripts/dev.sh`); `make setup` replaces image builds.

**#2 — Python 3.12, pinned via `uv`.**
The only system interpreter is 3.14.7. Wheel coverage for torch,
transformers and spaCy on 3.14 is not something this project's
reproducibility should depend on. `uv` provides 3.12 without touching the
system install. D9 asks for "3.11+", so this is inside spec.

**#3 — PostgreSQL 18.6, running in userspace, with pgvector compiled into the repo.**
D9 specifies PostgreSQL 16; 18.6 is what is installed, and it is a superset
for everything used here. The interesting part is *how* it runs: `sudo`
requires a password on this machine, so pgvector cannot be installed into
`/usr/lib/postgresql`. Instead `scripts/db.sh` compiles pgvector 0.8.1 into
`.pgext/` and points the cluster at it with PostgreSQL 18's
`extension_control_path` and `dynamic_library_path`. The cluster itself is
`initdb`-ed into `.pgdata/` on port 5433 under the ordinary user account.
Result: `CREATE EXTENSION vector` works with **zero privileged operations**.

*Caveat recorded deliberately:* `extension_control_path` is new in
PostgreSQL 18. On 17 or older this approach fails and pgvector must be
installed system-wide. `scripts/db.sh` checks the version and says so.

**#4 — Heavy ML dependencies live in an optional `[ml]` extra.**
torch, transformers, sentence-transformers, spaCy and datasets are needed
for the embedder default and for fine-tuning, but not for the API, the tool
layer or CI. Splitting them keeps CI fast and keyless.

### LLM layer

**#5 — Four providers behind one `LLMClient`: Anthropic, Groq, Gemini, Ollama, plus `FakeLLM`.**
Requested by the project owner. The specification already forbids
hard-coding a provider outside `LLMClient`, so this makes an existing rule
load-bearing. Routing is per agent via `provider:model` strings
(`LLM_SUPERVISOR=anthropic:claude-opus-5`), satisfying D2's per-agent model
requirement.

**#6 — Each adapter declares what it can enforce, and every call records what it got.**
Structured output is not uniform across providers, and D2/D4 rest entirely
on typed contracts. Rather than pretend otherwise, adapters declare an
`Enforcement` tier — `native_strict` (Anthropic `output_config`, Gemini
`response_json_schema`), `native_json` (Groq `response_format`, Ollama
`format`), or `prompted` — and every `Completion` carries the tier it
actually used plus its repair count. Contract adherence per provider is
therefore a measured quantity. See #7 and ablation 8.

**#7 — Every closed-value field in an agent contract must be a `Literal`, never a bare `str`.**
Measured, not assumed. Asked to route a request with
`agent: str`, `qwen2.5:7b-instruct` returned `"Legal Specialist"` and
`llama3.2` returned `"Jane Thompson"` — both schema-valid and both useless.
With `agent: Literal["knowledge","task","analysis"]` both returned `"task"`
first try. `native_json` constrains *syntax*; the enum is what constrains
*meaning*, because it compiles into the decoding grammar. This is what lets
D2's typed contracts survive a 7B local model, and it is a hard rule for
every contract written from Phase 6 on.

**#8 — Numeric bounds are not grammar-enforceable, so they get the repair loop.**
Same experiment: `confidence: float = Field(ge=0, le=1)` still produced
`100.0` and `8.0`. `ge`/`le` cannot be expressed in a JSON-Schema decoding
grammar, so Pydantic validation plus a bounded repair retry is the only
control. On exhaustion the call raises `ContractViolationError` carrying the
offending payload — never a silent default, because a silent default makes a
broken agent look like a working one.

**#9 — Default route is `ollama:qwen2.5:7b-instruct`.**
Free, local, offline, no credential. Warm latency ~5.1s;
`ollama:llama3.2:latest` is ~2.4s and fits the 4 GB GPU entirely, so it is
the fast-iteration option. Hosted providers are opt-in per agent.

**#10 — Anthropic adapter sends no `temperature` and no `thinking`.**
Current Claude models reject sampling parameters with a 400, and leaving
`thinking` unset runs the model's default adaptive mode. Spend is controlled
with `effort` instead.

### Data

**#11 — Embedder default is `BAAI/bge-small-en-v1.5` (384-d), and a dimension change is a migration.**
`chunks.embedding` is a fixed-width `vector(384)` because HNSW requires it.
`ollama:nomic-embed-text` is already downloaded locally but is 768-d, so
switching to it means a migration plus a full re-ingest — not a runtime
flag. `verify_dimension` and `/health` both fail loudly on a mismatch
rather than letting it silently corrupt every retrieval number.

**#12 — A `HashingEmbedder` exists for CI and is never allowed into a reported number.**
Hashed character trigrams, no torch, deterministic. It makes the tool,
chunker and repository tests runnable without the `[ml]` extra. It is not
semantic, is labelled as such in code, and the eval harness must refuse it.

**#13 — HNSW indexes are built, and the report will say they are not load-bearing.**
D5 and the RAG design call for pgvector ANN search, so the indexes exist and
the harness measures the real index path. At a few thousand chunks an exact
scan is already fast, so claiming the index is what makes retrieval work
would be false.

**#14 — `long_term_memories.source_turn_id` becomes a foreign key to `messages.id`.**
The specification names a `source_turn_id` but no `turns` table exists;
`messages` is the turn record.

**#15 — The reminder scheduler is its own process.**
An in-process scheduler fires every reminder once per API worker. The worker
claims due rows with `FOR UPDATE SKIP LOCKED`, making delivery at-most-once
even if the process is started twice.

### Architecture and process

**#16 — Verification read-backs are internal functions, not tools.**
The agent table lists `read_back_task`, `read_back_reminder` and a grounding
checker as Verification's tools, but the tool section says "exactly these
seven, add nothing else". Resolved by treating read-backs as deterministic
functions in `verification/`, called directly by the Verification node. An
LLM never proposes them, so they do not belong in a registry whose purpose
is to gate LLM proposals. The seven-tool list stands.

**#17 — Phase 1 builds the entire lifecycle graph with stub nodes.**
The specification's Phase 1 asks for a "trivial single-path response", but
the request lifecycle is a nine-stage pipeline that Phases 3, 5, 6, 7 and 8
all plug into. Building the real graph immediately, with pass-through nodes,
means each later phase *replaces one node* instead of rewriting the
lifecycle — and the trace shape stays stable from Phase 1 onward.

**#18 — Every eval-scenario assertion field is optional, and the runner reports `n/a` for unbuilt subsystems.**
Scenarios assert expected intent and expected routed agents, which do not
exist until Phases 3 and 6. Without optional assertions Phase 1 cannot
satisfy its own gate. With them, scenario files are written once and stay
stable across all ten phases.

**#19 — The LLM query-rewriter must copy temporal expressions verbatim.**
Reference resolution includes an LLM rewrite step, but the LLM is forbidden
from doing date arithmetic. If the rewriter turns "remind me about it on the
14th" into "…on 2026-10-14" it has done exactly that. The rewriter preserves
surface forms; the deterministic normaliser runs afterwards on the span.
This gets its own test.

**#20 — Intent taxonomy: 10 single-label intents plus separate structural outputs.**
Approved by the project owner. Each intent maps 1:1 onto an agent and a
tool, so intent accuracy directly predicts routing accuracy. Two of the
specification's eleven proposed classes were removed as classes:
`multi_step_request` becomes `is_multi_step` + `sub_intents` (it is
orthogonal to intent — "find the deadline and create a task" is both
`extract_information` and `create_task`), and `needs_clarification` is left
to the ambiguity detector that already measures it (it is a property of an
utterance *in context*, so annotator agreement as a flat class would be
poor, and it would double-count). `analyse_tasks` was added because
"how many tasks are overdue?" and "show my overdue tasks" hit different
tools and different agents.

**#21 — Entity types: 8 BIO tags.**
`DOCUMENT_REF`, **`TASK_REF`**, `TASK_TITLE`, `DATE_TIME_EXPR`, `PRIORITY`,
`STATUS`, `PERSON`, `REFERENCE_PRONOUN`. `TASK_REF` is an addition:
`update_task` and `set_reminder` both need a `task_id` slot, and without a
span for it the two most failure-prone tools have no measurable slot
filling. A reference *to* an existing task is not the same thing as a title
*for* a new one. `DATE_TIME_EXPR` stays a single tag because the normaliser
consumes the whole span. A tag for the extraction target was deliberately
omitted: the resolved standalone query already carries it to retrieval.

**#22 — CI runs lint, type check and the non-database tests only.**
Database-backed tests need PostgreSQL 18 plus a userspace pgvector build,
which a hosted runner does not have and which decision #1 rules out
solving with a container. Stated plainly rather than papered over: `make
check` runs everything locally, CI runs the keyless subset, and the
`needs_db` marker is the boundary.

**#23 — Ablation 8: provider × contract adherence.**
Added to the specification's seven. Once every call records its
`Enforcement` tier and repair count (#6), measuring whether the typed-contract
architecture survives a weak model costs almost nothing — and it tests the
claim behind D2 more directly than anything in the original list.

### Frontend

**#24 — Design system: cyan-biased cool neutrals, Archivo + IBM Plex Sans + IBM Plex Mono, three-pane console.**
This is an instrument for inspecting what the system did, so information
design leads and the type does real work: all data (chunk ids, latencies,
confidences, token counts) is set in IBM Plex Mono with tabular numerals.
Semantic good/warn/critical sit off the accent hue so state never reads as
emphasis. The signature element is the right-hand pipeline rail, which
renders the nine lifecycle stages as structure — the order *is* the
request's order, which makes it information rather than decoration. Full
rationale in `docs/DESIGN.md`.

**#25 — Unbuilt UI says which phase builds it.**
Navigation items and pipeline stages that do not exist yet render a phase
number instead of an empty success state. Costs nothing and keeps the UI
from implying capability the code does not have.
