# Grounded — conversational AI and autonomous agent platform

Turns a natural-language instruction into a context-aware, grounded, verified,
multi-step action. The anchor use case is a **document + task assistant**:
upload documents, ask questions about them, extract facts such as deadlines,
compare documents, and create tasks and reminders from what was found.

The contribution is combining conversational memory, grounded RAG,
supervisor-coordinated agents, controlled tool calling and explicit
verification in one architecture — and then **evaluating them together** on
multi-step scenarios rather than in isolation.

> **Status: Phase 10 of 10 complete.** All ten lifecycle stages are built.
> Register, upload a PDF/DOCX/TXT/Markdown document, ask a question and get a
> grounded answer with citations — or an honest refusal when the corpus does
> not support one. Create a task from what was found, chain a reminder onto it,
> and reconstruct the whole run from its trace in the browser.
>
> **Understanding.** A fine-tuned DistilBERT intent classifier and entity
> tagger with a hybrid LLM fallback, deterministic temporal normalisation,
> rule and LLM reference resolution, and an ambiguity detector that
> short-circuits the lifecycle to ask rather than guess. Measured on a test
> split disjoint in both templates and entity vocabulary, with seed variance
> reported.
>
> **Knowledge.** PDF, DOCX, TXT and Markdown ingestion with real page numbers;
> dense, hybrid and cross-encoder reranked retrieval behind config flags; and a
> two-signal sufficiency decision that takes the unsupported-answer rate from
> 1.000 to 0.000 on deliberately on-topic unanswerable questions — at the cost
> of declining roughly one answerable question in five.
>
> **Memory.** A sliding window with a running summary and tracked salient
> entities; a long-term store behind a deterministic write policy with
> provenance, which stored none of the three planted credentials across five
> evaluation runs.
>
> **Action.** A Supervisor that routes and holds no tools, three specialist
> agents, and seven tools behind a schema validator, a per-agent allowlist and
> an append-only audit log that records rejected proposals too. Multi-step
> plans chain on ids the executor produced, not ids a model invented.
>
> **Verification.** Action read-back against the stored row, citation validity
> against what retrieval actually returned, and lexical claim support. A
> success is never reported on an action whose read-back failed. Measured at
> 7/7 planted defects detected with 0 false positives on clean controls, and
> one documented known miss.
>
> **Evaluation.** Eleven end-to-end scenarios, seven ablations, and
> component-level evaluations for NLP, retrieval, memory and verification.
> `make eval-all` reproduces every number in `docs/EVAL_REPORT.md`.
>
> What is deliberately *not* here: token streaming (stage 8 can withhold a
> drafted answer, so streaming would show text the check then rejects), an NLI
> entailment checker, and live-model end-to-end latency.
> `docs/ARCHITECTURE.md` marks every layer's real status.

B.Tech minor project (two students). A functional proof of concept for an
academic NLP course — built to be correct, explainable and measurable, not to
be a production system.

---

## Setup

Requires **PostgreSQL 18+** client and server binaries, `uv`, `pnpm` and a C
compiler. No Docker, no `sudo`, no system services.

```bash
make setup              # deps, local Postgres + pgvector, migrations, .env
cd frontend && pnpm install && cd ..
make up                 # database + API + frontend; Ctrl-C stops everything
```

`make setup` compiles pgvector into `.pgext/` and `initdb`s a cluster into
`.pgdata/` on port **5433**, owned by your user. It touches nothing outside the
repository. This relies on PostgreSQL 18's `extension_control_path`; on 17 or
older, install pgvector system-wide instead (`scripts/db.sh` checks and says
so).

Then open <http://localhost:5173>. API docs are at
<http://localhost:8000/docs>.

### No API key is required

The default configuration runs entirely locally against Ollama, and the test
suite runs against a deterministic `FakeLLM`. Hosted providers are opt-in.

```bash
make llm-models         # which models each configured provider actually offers
```

To use a hosted provider, put a key in `.env` and point one or more agents at
it. Routing is per agent, so the Supervisor can run on a frontier model while
the rest stay local:

```ini
ANTHROPIC_API_KEY=sk-ant-...
LLM_DEFAULT=ollama:qwen2.5:7b-instruct
LLM_SUPERVISOR=anthropic:claude-opus-5
```

Supported: `anthropic`, `groq`, `gemini`, `ollama`, and `fake` for tests.

---

## Commands

| Command | What it does |
|---|---|
| `make up` | Database, API and frontend together |
| `make api` / `make frontend` / `make worker` | One process at a time |
| `make test` | Unit and integration tests — no API key, no network |
| `make check` | Everything CI runs: lint, type check, tests |
| `make eval` | Full evaluation harness → `eval/results/` |
| `make calibrate` | Measure where the evidence-sufficiency threshold should sit |
| `make nlp-data` | Regenerate the dataset and lock the frozen test split |
| `make nlp-baselines` | Run the rule, TF-IDF and LLM baselines → `eval/results/` |
| `make nlp-layer` | Evaluate references, temporal normalisation and ambiguity |
| `make nlp-variance` | Measure how much the comparison depends on the data seed |
| `make retrieval-eval` | Precision@K, Recall@K and the unsupported-answer rate |
| `make memory-eval` | Memory write precision and recall, with run-to-run variance |
| `make verify-eval` | Verification detection rate on a labelled injected-failure set |
| `make ablations` | Run the scenario suite under every ablation |
| `make eval-report` | Assemble `docs/EVAL_REPORT.md` from `eval/results/` |
| `make eval-all` | Reproduce every reported number (slow: retrains the models) |
| `make nlp-stats` | Print every statistic quoted in the dataset card |
| `make nlp-check` | Fail if the frozen test split has changed |
| `make train-nlp` | Fine-tune both models and write the comparison (~80 s on a GPU) |
| `make llm-models` | List each provider's available model ids |
| `make db-status` / `db-start` / `db-stop` | The local cluster |
| `make migrate` | Apply migrations |
| `make help` | All targets |

### Testing

```bash
make test          # 361 tests, ~25s with the database up
make eval          # 11 scenarios -> eval/results/latest.md
make eval-all      # every number in docs/EVAL_REPORT.md; slow, retrains the models
```

The harness needs the local database and the `[ml]` extra (for the real
embedder); `make setup` installs both.

Markers: `needs_db` (local cluster), `needs_ml` (the `[ml]` extra),
`live_llm` (real provider credentials; deselected by default).

CI runs lint, type check and the 40 tests that need neither a database nor
credentials. The database-backed tests need PostgreSQL 18 plus a userspace
pgvector build, which a hosted runner does not have — so they run locally via
`make check` and not in CI. This gap is real and recorded in
`docs/DECISIONS.md` #22 rather than hidden.

---

## Layout

```
backend/app/
  core/          config, logging, LLMClient (4 providers + fake), Embedder
  api/           routers, auth, schemas
  nlp/           inference wrappers, normaliser, resolver, ambiguity   (phase 3)
  memory/        short-term, long-term, write policy                   (phase 5)
  rag/           ingestion, chunking, retrieval, sufficiency           (phase 4)
  agents/        supervisor, knowledge, task, analysis, verification   (phase 6)
  tools/         schemas, validators, executor, audit                  (phase 1/7)
  verification/  action read-back and grounding checkers               (phase 8)
  graph/         LangGraph wiring and AgentState                       (phase 1)
  db/            models, migrations, repositories
worker/          reminder scheduler (separate process, SKIP LOCKED)
nlp/             dataset, training scripts, baselines, DATASET_CARD.md
eval/            scenarios, metrics, runner, ablations, results
frontend/        React + Vite + TypeScript console
docs/            ARCHITECTURE.md, DECISIONS.md, DESIGN.md, EVAL_REPORT.md
```

## Try it

```bash
make up
TOKEN=$(curl -s -X POST localhost:8000/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"email":"you@example.com","password":"a-long-enough-password"}' \
  | python -c 'import sys,json; print(json.load(sys.stdin)["access_token"])')

curl -X POST localhost:8000/documents -H "Authorization: Bearer $TOKEN" \
  -F "file=@your-document.md"

curl -X POST localhost:8000/chat -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"message":"What deadlines are in that document?"}'
```

The response carries a `request_id`; `GET /traces/{request_id}` returns the
full record of how it was produced — every stage, its latency, model and token
counts, every tool proposal and its validation outcome, and the configuration
snapshot that produced it.

Ask about something the documents do not cover and the system declines rather
than guessing:

> I could not find support for that in your uploaded documents, so I would
> rather not guess. (best similarity 0.421 is below the 0.55 threshold)

## Documentation

* **`docs/ARCHITECTURE.md`** — layers, the LLM boundary, data invariants, and
  what is actually implemented.
* **`docs/DECISIONS.md`** — every decision with its reason, including the two
  measured findings that shape all agent contracts (#7, #8) and the
  specification contradictions that had to be resolved (#16, #18, #19).
* **`docs/EVAL_REPORT.md`** — every measured number in one place, each with the
  command that produced it, and a closing section on what the numbers do not
  show. Generated, never hand-written.
* **`docs/DEMO.md`** — a twelve-minute walkthrough, including the minute that
  says what is not finished.
* **`docs/DESIGN.md`** — the frontend's palette, type and layout rationale.
* **`nlp/DATASET_CARD.md`** — how the dataset was built, what was hand-reviewed,
  and the limitations that bound every number measured on it. Read this before
  quoting an NLP figure.

## Out of scope

Enforced in code and documentation: unrestricted access to external systems,
autonomous financial/legal/medical decisions, training a foundation model from
scratch, native mobile apps, and unrestricted code execution by the LLM.

## Honesty policy

Metrics, latencies and accuracy figures in any report come from real runs of
the harness in `eval/`. Nothing is estimated and presented as measured. The
NLP dataset is synthetic plus hand-checked and is labelled as such everywhere
it appears. Where a component turns out **not** to help, the evaluation report
says so.
