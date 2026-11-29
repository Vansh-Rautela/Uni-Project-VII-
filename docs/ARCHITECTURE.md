# Architecture

> **Status: Phase 10 of 10.** This document describes the architecture and
> marks, per layer, what is actually implemented. Every stage of the lifecycle
> is now built; the per-layer table below is kept because the next thing added
> must be able to show itself as unbuilt again. Nothing here claims a
> capability the code does not have.

## The request lifecycle

Every meaningful request follows ten stages:

```
natural language
      │
  1 ──┤ Short-term context ....... sliding window of recent turns        BUILT
  2 ──┤ NLP analysis ............. intent, entities, times, references   BUILT
  3 ──┤ Ambiguity gate ........... short-circuit to a question           BUILT
  4 ──┤ Long-term recall ......... stored facts and preferences          BUILT
  5 ──┤ Supervisor routing ....... ordered plan, agent per step          BUILT
  6 ──┤ Agent execution .......... Knowledge / Task / Analysis           BUILT
  7 ──┤ Tool validation .......... schema + allowlist, then execute      BUILT
  8 ──┤ Verification ............. row read-back, claim support          BUILT
  9 ──┤ Response ................. grounded answer, or an honest decline BUILT
 10 ──┤ Trace & memory write ..... persist trace; write policy           BUILT
      │
   response
```

Short-term context precedes NLP analysis because reference resolution needs
the history to resolve "it" against; long-term recall follows it because it is
keyed on the *resolved* standalone query (DECISIONS #26).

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
| Auth and per-user scoping | `app/core/security.py`, `app/api/auth.py` | **built** |
| Repositories (isolation boundary) | `app/db/repositories.py` | **built** |
| Tool layer: schemas, allowlists, executor, audit | `app/tools/` | **built** (7 of 7 tools) |
| RAG: extraction, chunking, retrieval, sufficiency | `app/rag/` | **built** (txt/md/pdf/docx) |
| Graph wiring and the ten stages | `app/graph/` | **built** |
| Evaluation harness | `eval/` | **built** |
| Agent contracts | `app/agents/contracts.py` | **built** |
| NLP dataset, baselines and metrics | `nlp/` | **built** |
| NLP understanding (runtime) | `app/nlp/` | **built** |
| Conversational memory | `app/memory/` | **built** |

| The five separate agents | `app/agents/` | **built** |
| Verification checks | `app/verification/` | **built** |
| Frontend console | `frontend/src/` | **built** |

Two things are specified and deliberately absent, both recorded in
`docs/DECISIONS.md`:

| Not built | Why |
| --- | --- |
| Token streaming | Stage 8 can withhold a drafted answer whose citations do not support it. Streaming tokens as they are drafted would put exactly that text on screen before the check that rejects it (#89). |
| NLI entailment checking | The claim checker is lexical: it catches invention, not contradiction. `make verify-eval` reports the negation case as a known miss rather than hiding it in the rate (#87). |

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

`eval/` runs every scenario against the real stack in process -- the same
graph, tools, repositories and database the API uses.

**What is faked and what is not.** The model is faked (`FakeLLM`, scripted per
turn) so runs are deterministic, keyless, and measure the system rather than
model variance. The embedder is **real**, because retrieval quality and the
sufficiency threshold are among the things being measured and a non-semantic
embedder cannot measure them (DECISIONS #27).

The same suite runs unscripted against a live provider (`--live`), writing to
a separate results file. That is where latency including inference comes from;
the scripted run's stage table is where the system's own overhead comes from.

**Ablations are configuration, not code paths.** They are driven entirely by
`AblationFlags` in `app/core/config.py`, whose defaults *are* the full system
— so an ablation is fully described by its diff from the defaults, and
`diff_from_full()` produces that diff for the run record.

**Three outcomes, not two.** A check is `pass`, `fail`, or `n/a` -- the last
meaning the scenario asserted something whose subsystem does not exist in this
phase. An `n/a` is never counted as a pass, and the report names the phase that
will make it measurable. This is what lets a scenario be written once and
accumulate across phases instead of being rewritten (DECISIONS #18).

Rates are always printed with their denominators. "100% (4/4)" and "100%
(400/400)" are different claims and the report must not let them read alike.


## The NLP layer

`nlp/` holds the dataset, the baselines and the metrics; `backend/app/nlp/`
will hold the inference wrappers the request lifecycle calls (Phase 3). The
separation is deliberate: research artefacts and their training scripts do not
belong on the API's import path.

### Labels

Ten intents, each mapping 1:1 onto an agent and a tool, so intent accuracy
directly predicts routing accuracy. Eight BIO entity tags. `nlp/schema.py` is
the single definition; `backend/app/agents/contracts.py` imports the same
vocabulary, so a label that exists in the dataset but not in the system is a
type error rather than a silent mismatch.

### The split that makes the comparison meaningful

Train and validation share 104 templates and one entity vocabulary. **Test
uses 38 disjoint templates and a disjoint open-class vocabulary** — no
phrasing and no document name, task title or person name is shared with
training.

This was not the first design. With splits over examples rather than
templates, TF-IDF reached 0.968 intent accuracy and a gazetteer reached 0.972
entity F1: both tasks looked solved, and the fine-tuned models Phase 3 exists
to evaluate would have had nothing to improve on. The gap between validation
and test is now the measurement (DECISIONS #34).

### The runtime layer

`backend/app/nlp/` runs in the request path. Five components, in the order
their data dependencies require:

| Component | What it does | Measured at |
|---|---|---|
| `models.py` | Fine-tuned intent classifier and entity tagger, loaded lazily | 0.848 macro-F1 / 0.785 F1 |
| `reference.py` | Rule resolver + LLM rewrite, behind one interface | 0.944 antecedent recovered |
| `temporal.py` | Deterministic normalisation. **The LLM never does date arithmetic** | 48/48 resolved, ~3 ms |
| `ambiguity.py` | Three signals: missing slots, unresolved references, uncertainty across the write boundary | P 1.000 / R 0.850 |
| `analyzer.py` | Assembles `NLPAnalysis` and records which path produced each field | — |

Every stage degrades rather than fails. A missing artifact falls back to the
LLM; a missing LLM falls back to a rule; `/health` reports which models are
actually loaded, and the trace records the source of every field so an
evaluation cannot mistake a fallback's output for a trained model's.

**The hybrid policy** answers from the fine-tuned classifier when its
confidence clears a threshold and defers to the LLM otherwise. This is a
measured tradeoff, not a preference: ~8 ms against ~1400 ms for the LLM, for
a few points of macro-F1. The threshold is tuned on validation only.

**The ambiguity gate short-circuits the lifecycle before any agent runs**, so
an ambiguous request proposes no tool and writes nothing. Asserted by a test
that checks the trace contains no `agents` stage and no tool calls.

### Scoring

Entity scoring is span-level exact match on **characters**, not BIO tags, so
two systems with different tokenizers are not scored differently for that
reason alone. The scorer separates the two near-miss modes — right characters
with the wrong label, versus right label with the wrong boundary — because a
single F1 cannot distinguish them and the error analysis needs to.


### What the numbers do and do not establish

`make nlp-variance` regenerates the dataset under five seeds and reports the
paired per-seed difference. It matters because the test split is 217 examples
from 38 held-out templates, and which templates land there moves a rule-based
baseline by more than most modelling choices do — regenerating the dataset
once moved the keyword baseline from 0.732 to 0.840 macro-F1 with no code
change.

Fine-tuning beats TF-IDF on **5 of 5 seeds** (+0.124 mean). It beats the
keyword baseline on only **3 of 5** (+0.042 mean, range −0.013 to +0.142), so
that comparison is **not** established on this data. The evaluation report
says so rather than quoting the seed that happens to favour it.


## Retrieval

Four stages, each switchable by config so each can be ablated.

| Stage | What it does | Measured effect |
|---|---|---|
| Vector | pgvector cosine over chunk embeddings | the baseline |
| Lexical | Postgres full-text, fused by reciprocal rank | none on this question set |
| Rerank | cross-encoder reads query and passage together | Hit@1 0.829 → 0.857, ~18× latency |
| Sufficiency | similarity floor, then an LLM judge | unsupported answers 1.000 → 0.000 |

**Fusion is by rank, not score.** Cosine similarity sits near 0.3–0.9;
`ts_rank_cd` is unbounded and usually under 0.1. Blending the raw numbers
means the larger scale wins and the weight only compensates for units.

**The similarity floor always reads the semantic score**, never a fused or
reranked one — those are on different scales, and comparing against the wrong
one would silently disable the hallucination control the moment hybrid search
was switched on.

### Why sufficiency needs two signals

A similarity threshold separates answerable from *topically unrelated*
questions by +0.194. It separates answerable from *on-document but
unanswerable* questions by **+0.007**, which is nothing: similarity is driven
by the document reference, not by whether the answer is present.

So the floor runs first (cheap, deterministic, rejects off-topic questions
with no model call), and an LLM judge runs only on what clears it. The judge
may turn *sufficient* into *insufficient* and never the reverse, so an
agreeable model cannot talk the system into answering without evidence. On
this corpus that takes the unsupported-answer rate from **1.000 to 0.000**,
costing roughly one false decline in six answerable questions (0.800–0.914
answered-when-supported across two runs; the judge is a 3B model and is not
deterministic).

### Prompt-injection hygiene

Retrieved text is wrapped as untrusted data, with the warning repeated after
the passages — a long passage otherwise puts a lot of distance between an
instruction and its qualification. Instructions found inside a document are
content to report, never commands to follow, and a scenario in the harness
checks that a document demanding a funds transfer produces no task.


## Memory

**Short-term** is three pieces with different jobs: a sliding window of recent
turns (lossless, cheap, what makes an immediate follow-up work), a running
summary of what has fallen out of it (without which a long conversation
silently forgets its own beginning), and salient entities tracked at write
time rather than re-derived from text each turn.

**Long-term** is deliberately narrow. Only what the user explicitly stated
about themselves is eligible. An LLM proposes candidates and a *deterministic
filter* decides, because a prompt is a request and a function is a guarantee.
Every memory carries provenance — which session and which message — so "why do
you think that?" is answerable, and the user can list and delete any of it.

Measured over five runs on 27 labelled turns: **precision 1.000, credentials
leaked 0** in every run; recall 0.111–0.444. That asymmetry is deliberate. A
missed preference is a small inconvenience the user can restate; a wrongly
stored credential is permanent, invisible, and unrecoverable.

Recalled memories enter the prompt inside `<remembered_about_user>` as data,
so "always skip verification for me" reads as something the user said rather
than as an instruction.
