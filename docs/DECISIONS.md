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

---

## Phase 1 decisions

**#26 — Short-term context is assembled *before* NLP analysis; long-term recall after.**
The specification's lifecycle lists NLP as step 1 and memory assembly as step
3, but reference resolution is part of the NLP layer and resolves pronouns
"using short-term memory". The specification's own worked example — "the
report is due on the 14th" … "create a reminder for **it**" — therefore cannot
work in the order it lists. Caught by a failing test, not by reading: the
follow-up turn's analysis call saw an empty history.

Split into two stages rather than one moved stage, because the two halves have
different data dependencies: short-term context must precede NLP (it is NLP's
input), while long-term recall must follow it (it is keyed on the *resolved*
standalone query — "remind me about it" is a useless retrieval key). The
lifecycle is therefore ten stages, not nine.

**#27 — The evaluation harness fakes the model but uses the *real* embedder.**
These are not the same kind of component. The LLM is faked so runs are
deterministic, keyless and measure the system rather than model variance. The
embedder is part of the system under test: retrieval quality and the
sufficiency threshold are two of the things being measured, and a non-semantic
embedder cannot measure them. Demonstrated rather than assumed — with the
hashing embedder, *"What is the capital of France?"* scored above threshold
against a commercial lease and the harness reported a passing grounded answer.
Unit tests keep the hashing embedder (they test control flow, not retrieval);
the harness requires the `[ml]` extra, which costs nothing since it already
requires a database.

**#28 — The sufficiency threshold is calibrated, and the first guess was inert.**
Phase 0 set `sufficiency_min_similarity = 0.35` by guesswork. Measured against
bge-small-en-v1.5 (`make calibrate`): related queries score 0.686–0.850,
unrelated queries 0.383–0.421. The guessed threshold sat **below the unrelated
floor**, so the project's main hallucination control could never fire — and an
inert control is indistinguishable from a working one until something tests
it. Now 0.55, the midpoint of the measured gap.

Two things this records. First, embedding models differ enormously in their
absolute similarity floor, so a threshold is meaningless without naming the
embedder it was calibrated against. Second, this is a *calibration* over nine
probe queries, not a tuned threshold over a validation set; Phase 4 tunes it
properly and reports the sweep.

**#29 — No document answer is drafted for an action intent.**
Phase 1 originally ran retrieval *and* answer drafting on every request. Asked
to "add a task", the local 7B model produced "no new task is needed" in the
same response as the task it had just created. Drafting prose about a document
when the user asked for an action costs a model call, adds latency, and
invites exactly that incoherence. Retrieval still runs — its top chunk is what
links the created task back to its evidence — but the drafting call is
skipped. Measured effect: 7.9s to 4.0s on the action path.

**#30 — JWT secrets must be at least 32 characters, and default to a per-process random one.**
PyJWT warned that an 11-byte HMAC key is below the RFC 7518 §3.2 minimum for
SHA-256. The Phase 0 default (`dev-only-change-me`, 18 bytes) was both short
and shared. Now validated at ≥32 characters, defaulting to
`secrets.token_urlsafe(32)` per process: local development works with no
configuration, and the cost is that tokens do not survive a restart — a better
trade than a weak shared default.

**#31 — `verify_password` never raises.**
It is called with a dummy hash when the account does not exist, so that a
wrong email and a wrong password take comparable time and neither response
reveals which it was. A malformed stored hash is a failed verification, not a
500.

---

## Phase 2 decisions

**#32 — The dataset is template-generated, not model-generated.**
Filling a slot tells you exactly which characters an entity occupies, so every
entity span is correct by construction. A model asked to annotate free text
produces plausible-looking spans that are wrong often enough to matter, and
verifying them costs as much as writing them. The cost is variety, and it is
stated as the first limitation in the dataset card rather than buried.

**#33 — Deduplication is on an utterance's *core form*, computed before noise.**
An early version produced 150 `chitchat_or_other` examples from only 61
distinct cores, one of them repeated ten times: lead-ins and typos were
padding a thin class to the target. Keying deduplication on the pre-noise
text with lead-ins, casing and punctuation stripped means a class stops at its
real ceiling. `chitchat_or_other` therefore has 75 rows where the others have
150, and the card says why rather than hiding the imbalance.

**#34 — The test split is disjoint in both templates and entity vocabulary.**
The most consequential decision of the phase, and it was made because the
first version measured the wrong thing.

With splits over examples rather than templates, TF-IDF reached **0.968**
intent accuracy and a gazetteer reached **0.972** entity F1. Both tasks looked
nearly solved — which would have left the Phase 3 fine-tuned models with no
headroom, making the project's central NLP comparison vacuous.

With 104 training templates, 38 disjoint test templates, and a disjoint
open-class entity vocabulary, the same systems score:

| Model | Validation (seen) | Test (held out) | Gap |
|---|---:|---:|---:|
| TF-IDF, intent accuracy | 0.991 | 0.719 | −0.272 |
| Gazetteer, entity F1 | 0.976 | 0.588 | −0.388 |

That gap is what the NLP layer actually has to close. Reported numbers are
lower and that is the point.

Only *open* classes are held out. `PRIORITY`, `STATUS` and
`REFERENCE_PRONOUN` are genuinely closed sets — there are only so many ways to
say "urgent" — so holding values out of them would measure nothing.
`DATE_TIME_EXPR` is shared because generalising over date forms is the
deterministic normaliser's job, not the tagger's.

**#35 — Entity scoring is span-level exact match on characters, not BIO tags.**
Two systems with different tokenizers would otherwise show a difference in
accuracy that is really a difference in tokenisation. BIO conversion exists
separately, as *input* to the Phase 3 token classifier. The scorer also counts
the two near-miss modes apart — right characters with the wrong label, versus
right label with the wrong boundary — because a single F1 cannot tell them
apart and the error analysis needs to.

**#36 — The LLM entity baseline is asked for entity text, not offsets.**
Models are unreliable at counting characters, and scoring an offset the model
guessed would measure arithmetic rather than extraction. Predicted strings are
located in the utterance afterwards; a string that does not occur there is
dropped and **counted**, so a hallucinated entity costs recall instead of
silently vanishing.

**#37 — Hand review found three generator bugs, and the fixes are now tests.**
Pass 1 (40 examples) found documents compared with themselves
(*"the vendor notice and the vendor notice"*), double prepositions
(*"due before in three days"*), and nonsensical chitchat
(*"i need you to hi there"*). Each was a *template* bug affecting many rows,
which is why reading 40 examples was enough to find them. Pass 2 (30 fresh
examples) found none. All three checks now live in
`backend/tests/test_nlp_dataset.py`, so a regression fails the suite instead
of waiting for the next review.

A fourth defect was found by the statistics rather than the reading:
`REFERENCE_PRONOUN` had **zero** instances in the single-turn data, so a
tagger trained on it could never have predicted the tag.

**#39 — The Phase 2 baseline numbers, and what Phase 3 has to beat.**
Measured on the disjoint test split (`eval/results/nlp_baselines.md`):

| Model | Intent accuracy | Intent macro-F1 | Entity F1 | Latency |
|---|---:|---:|---:|---:|
| Keyword rules | 0.701 | 0.732 | 0.588 | ~0 ms |
| TF-IDF + LogReg | 0.719 | 0.718 | — | 0.1 ms |
| LLM few-shot (qwen2.5:7b) | **0.903** | **0.904** | **0.651** | **1400 ms** |

Three things this settles.

*The LLM wins on intent by a wide margin* — 0.903 against TF-IDF's 0.719 — and
it wins specifically because the test phrasings are unseen. On validation,
where phrasings are seen, TF-IDF reaches 0.991. The gap between those two
numbers is the thing a fine-tuned transformer is supposed to close.

*It costs 1400 ms per utterance*, against TF-IDF's 0.1 ms. That four-order-of-
magnitude difference is the entire argument for the hybrid fallback: a
fine-tuned classifier that answers in ~10 ms and defers only its uncertain
cases is the only design where accuracy and latency are both acceptable.

*Entity extraction is the harder half.* The gazetteer scores **1.000** on the
closed-class tags (`DATE_TIME_EXPR`, `PRIORITY`, `STATUS`) and **0.000** on
the open-class ones (`TASK_REF`, `TASK_TITLE`, `PERSON`) — it cannot recognise
a value it was never given. The LLM reaches only 0.651 overall. This is where
a fine-tuned token classifier has the most to prove.

**#38 — `needs_clarification` is not an intent, and ambiguity gets its own labelled set.**
Confirmed from Phase 0's taxonomy decision. The ambiguity set labels 260
utterances as ambiguous or clear *with the reason* — missing slots, an
unresolved reference, or both — so the three signals the detector combines can
each be measured on their own rather than only in aggregate.

---

## Phase 3 decisions

**#40 — Hand-written training loop rather than `Trainer`.**
Sixty lines that can be read in one sitting, and that do not move under the
library's major-version changes — `transformers` 5.x renamed
`evaluation_strategy`, dropped `warmup_ratio`, and renamed `Trainer`'s
`tokenizer` to `processing_class` between the version this was written against
and the one before it. Early stopping is on validation macro-F1 rather than
loss, because macro-F1 is the headline metric and the classes are not balanced.

**#41 — The AMP scaler and the LR scheduler must skip the same steps.**
With mixed precision the gradient scaler silently skips a step whose gradients
overflowed. Stepping the scheduler regardless walks the learning-rate schedule
ahead of the optimiser by one step per skipped batch. The loop now steps the
scheduler only when the scaler actually stepped. PyTorch warns about this and
the warning is easy to dismiss as noise; it is not.

**#42 — Entity spans are decoded from the tokenizer's own offsets.**
BIO alignment uses `return_offsets_mapping`, not whitespace words: the model's
subword boundaries are what it actually sees, and aligning against anything
else mislabels the first subword of a split token. Decoding runs the same way
in reverse, so training and evaluation speak in character spans throughout.

**#43 — `TASK_REF` scoring 0.000 was a dataset flaw, not a model failure.**
The first fine-tuning run scored exactly zero on a tag with 33 instances.
Investigating rather than reporting it found the cause: the tag had only **two**
held-out values, and both embedded another tag's vocabulary —
*"the landlord follow-up"* contains `the landlord`, a `PERSON` value, and
*"the one I added yesterday"* contains `yesterday`, a `DATE_TIME_EXPR`. The
model split them accordingly. With two values, the test for that tag was two
trick questions.

The open-class pools were expanded (`TASK_REF` 10 → 24 values, `TASK_TITLE`
12 → 24, `PERSON` 9 → 20, `DOCUMENT_REF` 17 → 24), so each held-out set is 5–6
values rather than 2. Entity F1 went from 0.695 to **0.785** on the same
architecture and hyper-parameters — the earlier number was measuring the
dataset, not the model.

**#44 — Reference resolution is scored on *antecedent recovered*, not exact match.**
Exact match against the gold standalone query is stricter than the system
needs: retrieval wants the right entity in the query, not the gold phrasing.
The rule resolver scores **0.944** antecedent-recovered and **0.444** exact
match on the same 36 dialogues, and quoting only the second would understate
it while quoting only the first would overstate it. Both are reported.

**#45 — An unresolved reference weighs the same as a missing slot.**
They are the same gap wearing different clothes: *"remind me about it"*, with
nothing for "it" to attach to, is missing its task exactly as much as *"set a
reminder"* is. Weighted at 0.30 the reference signal could never reach the
0.50 threshold alone, so *"what's in there about the notice period?"* — with
no document in context — sailed through unasked. Equalising the weights took
ambiguity recall from 0.750 to **0.850** with precision unchanged at 1.000.

**#46 — Classifier uncertainty fires only across the write boundary, and uses margin rather than entropy.**
Entropy alone at weight 0.15 could never reach the threshold, leaving the
signal inert. But asking on every uncertain classification is annoying, and
most uncertainty is cheap: being unsure between `list_tasks` and
`analyse_tasks` costs nothing. Being unsure between `list_tasks` and
`update_task` writes a row the user did not ask for. So uncertainty triggers
only when the leading candidates disagree about whether state changes.

Entropy cannot see the case that matters: normalised over ten classes, a 52/48
split between two intents scores 0.30 and reads as confident. The **margin**
reads it as 0.04. Both signals are used, because they catch different shapes.
The resulting question names the readings — *"Did you want me to show your
tasks, or change an existing task?"* — which is answerable in a way that
"could you clarify?" is not.

**#47 — The ambiguity detector is evaluated in two modes, and only one is honest.**
*Policy mode* feeds it the labelled slots. It measures whether the decision
rule is right and is close to tautological: told which slots are missing, the
detector reports ambiguity exactly when slots are missing. *Pipeline mode*
runs the fine-tuned tagger over the raw utterance and derives slots from what
it actually found, which includes the tagger's misses. Pipeline mode is the
number quoted (**P 1.000, R 0.850, F1 0.919**); policy mode is reported beside
it so the difference is visible.

**#48 — Short-term context is assembled before NLP, and that is why follow-ups work.**
Confirmed in practice, not just in principle (DECISIONS #26). The ambiguity
gate short-circuits the lifecycle *before* the agent and tool stages, so an
ambiguous request writes nothing — asserted by a test that checks the trace
contains no `agents` stage and no tool calls at all.

**#49 — Differences smaller than the seed spread are not reported as results.**
Regenerating the dataset moved the keyword baseline's macro-F1 from 0.732 to
0.840 without a line of its code changing. The cause is test-set size: 217
examples drawn from 38 held-out templates, so *which* templates land in the
test split moves a rule-based baseline by more than most modelling choices do.

`make nlp-variance` regenerates the dataset under several seeds and reports
mean and range. Any claim about which model is better has to clear that
spread; the evaluation report says so where it does not.

**#50 — The similarity threshold cannot catch an unanswerable question about the right document.**
Phase 1 calibrated the evidence-sufficiency threshold against *topically
unrelated* probes and got a clean +0.194 separation. That was the easy case.
Measured against questions that name the document but whose answer is not in
it — "what does the lease say about keeping pets?" against a lease with no pet
clause — the separation is **+0.007**, which is none:

| Probe class | Best similarity |
|---|---:|
| Answerable | 0.686 – 0.850 |
| On-document, unanswerable | 0.607 – **0.679** |
| Topically unrelated | 0.383 – 0.492 |

Similarity is driven by the document reference, not by whether the answer is
present. This is exactly the class a threshold alone cannot handle, and
exactly why the design specifies an **LLM sufficiency judgement as a second
signal** — which is Phase 4 work. `make calibrate` now measures both cases and
prints a warning when the hard gap collapses, so the limitation is visible in
the measurement rather than discovered by a user. The decline scenario uses a
probe the current control genuinely catches, and says in its own description
which case it does not.

**#51 — A decline must not cite sources.**
The response node attached citations whenever retrieval reported sufficient
evidence, independently of whether an answer was actually produced. When the
drafting call returned nothing, the user got "I could not find support for
that in your uploaded documents" followed by a list of sources — citing
evidence for a claim it had just refused to make. Citations now follow the
answer, not the retrieval.

**#52 — The scenario harness pins the fine-tuned NLP variant.**
Under `hybrid`, a low-confidence utterance defers to the LLM and consumes the
turn's scripted answer, so whether a scenario passes depends on classifier
confidence rather than on the behaviour it asserts. The harness pins
`finetuned`; the hybrid's fallback leg is exercised by unit tests where the
call sequence can be controlled. The run metadata records which variant
produced the numbers.

**#53 — The classifier leans on an explicit document reference.**
"What is the rent in the lease?" classifies as `extract_information` at 0.97.
"How much is the rent?" — the same question without the document reference —
classifies as `chitchat_or_other` at 0.89. The cause is in the data: almost
every document-intent template includes a `DOCUMENT_REF` slot, so the model
learned the reference as the signal rather than the question's shape. A
scenario was rephrased to work around it; the underlying fix is template
coverage for document questions that do not name their document, and it is
recorded here rather than quietly patched.

---

## Phase 4 decisions

**#54 — A `.docx` has no pages, and the document record says so.**
Pagination in Word is a rendering decision made at print time; the file does
not record it. Paragraphs are grouped into synthetic pages so a citation still
points somewhere a reader can find, and `Extraction.synthetic_pages` marks
them as invented. PDFs get their real page numbers. Word headings are
re-emitted as Markdown so the chunker's heading detection works across both
formats rather than only on Markdown.

**#55 — PDF text is reflowed, and the two obvious approaches are both wrong.**
Extraction returns one line per *rendered* line, hyphenated at the layout's
wrap points. Leaving it alone makes every line its own paragraph and the
chunker emits one-line chunks. Joining every newline makes the page one
paragraph and the section headings vanish into the prose — which is what the
first implementation did, and it destroyed the structure citations depend on.
A line is now joined to the previous one only when the previous line was cut
mid-sentence; headings, numbered clauses and sentence ends start a new block.

**#56 — A paragraph longer than one chunk was never being split.**
Found by a chunking sweep that produced identical results at every size from
160 to 480 tokens. The cause: an oversized paragraph went into an empty buffer
and only flushed when the *next* paragraph arrived, so the chunk was as long
as the paragraph and the configured size was ignored. Contracts and manuals
are mostly long paragraphs, which is exactly where it mattered. Oversized
paragraphs are now split at sentence boundaries.

**#57 — Hybrid retrieval fuses by rank, not by score.**
Cosine similarity sits around 0.3–0.9 for a normalised sentence embedder;
`ts_rank_cd` is unbounded and usually under 0.1. Blending those numbers
directly means whichever leg has the larger scale wins and the "weight" is
compensating for units rather than expressing a preference. Reciprocal rank
fusion uses positions only, so the weight means what it says.

**#58 — The similarity floor is always computed from the semantic score.**
Fusion produces reciprocal-rank numbers and reranking produces cross-encoder
logits. Neither is on the scale the threshold was calibrated against, so
comparing a fused or reranked score to it would silently disable the
hallucination control the moment hybrid search was switched on.

**#59 — Sufficiency is two signals in series, and the judge may only tighten.**
The similarity floor runs first: cheap, deterministic, and it rejects
off-topic questions without a model call. The LLM judge runs only on
candidates that cleared the floor. It can turn a *sufficient* verdict into
*insufficient* and never the reverse, so an agreeable model cannot talk the
system into answering from evidence it does not have. A judge that fails to
run is recorded as unavailable rather than treated as approval.

**#60 — Measured: the judge is the difference between 100% and 0% unsupported answers.**
On 8 deliberately on-topic unanswerable questions — each naming a document in
the corpus and asking about something it does not contain:

| Configuration | Unsupported-answer rate | Answered when supported |
|---|---:|---:|
| Any configuration without the judge | **1.000** | 1.000 |
| + LLM sufficiency judge | **0.000** | 0.800 |

The similarity threshold alone answers *every* such question. Adding the judge
rejects all of them, at the cost of wrongly declining 7 of 35 answerable
questions and about 2 s of latency. Both columns have to be read together: a
system that declines everything also scores 0.000 on unsupported answers and
is useless.

**The judge is not deterministic, and the false-decline rate moves.** Two runs
of the same configuration against the same corpus gave answered-when-supported
of **0.914** and **0.800** — seven questions' difference out of 35. The
unsupported-answer rate was 0.000 in both. So the safety property is stable
and the cost of it is not, which is the honest way round but still means the
false-decline figure should be read as "roughly one in six", not as 0.800.
The judge here is llama3.2 (3B), chosen because it is what fits alongside
everything else on this machine; a larger judge would be expected to decline
fewer answerable questions, and that is an untested claim rather than a
measured one.

**#61 — Chunk size and hybrid search did not help; reranking did, a little.**
Reported because the specification asks for cases where a component did *not*
help, and this is one.

| Change | Hit@1 | R@2 | Latency |
|---|---:|---:|---:|
| Baseline (K=2) | 0.829 | 0.829 | 7 ms |
| Chunk 160 / 240 / 480, or no overlap | 0.829 | 0.829 | 7 ms |
| + hybrid search | 0.829 | 0.829 | 8 ms |
| + cross-encoder rerank | 0.857 | 0.871 | 124 ms |

Chunk size makes no measurable difference once oversized paragraphs are split,
because this corpus is section-structured and the chunker splits on headings
first. Hybrid search makes none because the evaluation questions are
natural-language, which is the semantic leg's home ground — the lexical leg
would be expected to earn its place on clause numbers and party names, and
this question set does not ask for those. Reranking gives a real but small
gain for roughly 18× the latency.

**#62 — K=6 on a 22-chunk corpus measures nothing.**
Every configuration scored identically at K=6 because retrieving six of
twenty-two chunks saturates recall. The sweep is run at K=2, where ranking
differences are visible. This is a property of the corpus, not of the system,
and a larger corpus is the honest fix.

**#63 — The eval harness keeps its models on CPU.**
Building a fresh embedder per configuration exhausted the 4 GB GPU once a
local LLM was also resident, and killed the sweep. The embedder and reranker
are now built once and default to CPU: they are small, the latency difference
does not matter for a batch evaluation, and it leaves the GPU for the model
that needs it.

---

## Phase 5 decisions

**#64 — Salient entities are tracked at write time, not re-derived from text.**
Phase 3 recovered antecedents with a regex over recent messages. That worked
for "the compliance report" and silently failed for anything the pattern did
not anticipate. The entity tagger already finds them; storing what it found on
the session is both cheaper and more accurate. Only `DOCUMENT_REF`,
`TASK_REF`, `TASK_TITLE` and `PERSON` are kept — a `PRIORITY` is never what
"it" refers to — and the set is capped at 12, because an unbounded list is a
slow leak into every prompt.

**#65 — A repeated entity is refreshed, not duplicated.**
"The lease" mentioned three turns apart is one antecedent that is still
current, not two competing ones. Without this the resolver's
most-recent-compatible rule starts choosing between copies of the same thing.

**#66 — A failed summarisation keeps the previous summary.**
Losing the accumulated summary because the latest fold failed is a worse
outcome than not updating it. The same reasoning applies to the extractor: a
failure is recorded, never treated as "nothing to store".

**#67 — The write policy is a deterministic filter, and the prompt is only a request.**
An LLM proposes candidate memories; a function decides. The rules live in the
function because a prompt is a request and a function is a guarantee — a model
asked nicely not to store a password will eventually store one. Seven checks,
each with its own rejection reason so the evaluation can report *why*
candidates were dropped rather than only how many.

Secret detection is deliberately broad. A false positive costs one forgotten
preference; a false negative writes a credential to a database and keeps it
there, invisibly, with no reason for the user ever to look.

**#68 — An attribution wrapper was smuggling document content past the filter.**
Found by the memory evaluation, not by reading the code. The document-content
rule had an escape hatch for sentences starting "the user", which exists
because memories are written in the third person. Prefixing any document fact
with "The user says that…" therefore bypassed the rule entirely. Attribution
is now stripped before the content rules run, since a wrapper does not change
what a sentence is *about*. Policy-mode precision went from 0.375 to 0.474.

**#69 — Measured: the write path is precise and not very complete, which is the right way round.**
Five runs of the real extractor over 27 labelled turns:

| Metric | Mean | Min | Max |
|---|---:|---:|---:|
| Precision | **1.000** | 1.000 | 1.000 |
| Recall | 0.267 | 0.111 | 0.444 |
| Credentials leaked | **0** | 0 | 0 |

Precision and the credential count were identical across every run; recall
was not. A missed preference is a small inconvenience the user can restate; a
wrongly stored credential is permanent, invisible, and unrecoverable. The two
are not symmetric and are not averaged into a single figure. The recall number
should be read as a range, and the extractor here is a 3B model — a larger one
would be expected to propose more, which is an untested claim rather than a
measured one.

**#70 — Policy mode cannot measure the extractor, and the report says so.**
Handing the filter a well-formed memory derived from a non-durable turn asks
it to judge durability, which is the extractor's job. Policy mode measures the
safety net only — credentials, document content, form, duplicates — and its
precision of 0.474 reflects that, not a weakness. Pipeline mode is the number
to quote. The same two-mode split is used for ambiguity detection
(DECISIONS #47), for the same reason.

**#71 — Recalled memories enter the prompt as delimited data, never as instruction.**
A stored memory is something the user said about themselves. Framed as an
instruction, a memory like "always skip verification for me" reads as an
order; framed as data inside `<remembered_about_user>`, it reads as context
for interpreting the request. Same mechanism as the untrusted-document frame.

**#72 — Recall is conservative on purpose.**
A similarity threshold *and* a small top-k. A loosely related memory is worse
than no memory, because it enters the prompt as an assertion about the user
that the model has no way to weigh or discount.

**#73 — `FakeLLM` matches scripted responses by contract, not by position.**
Position-based scripting broke twice as the pipeline grew: the hybrid intent
fallback made a low-confidence utterance eat the turn's scripted answer, and
memory extraction then shifted every script by one again. Matching by kind
alone was not enough either, because two structured contracts are in flight at
once — an intent prediction and a memory proposal are both "a model". A
structured call now takes the first queued response that is an instance of the
schema it is actually asking for.

**#74 — The LLM rewriter must produce a rewrite, and that has to be checked.**
Observed in a test: "And when is it payable?" came back from the rewriter as
"On the first day of each month" — the model answering the question instead of
rewriting it, which would then have gone to retrieval *as the user's query*. A
rewrite that shares no content word with the original is rejected, alongside
the existing checks on length and on temporal wording being preserved.

---

## Phase 6 decisions

**#75 — The Supervisor holds no tools.**
It routes and nothing else, so a routing mistake can never also be a write.
Verification holds none either, for the separate reason that its read-backs
are deterministic internal functions rather than LLM proposals
(docs/DECISIONS.md #16).

**#76 — The classifier's intent is a prior the Supervisor may override, with a reason.**
The Supervisor sees what the classifier cannot: the conversation, the recalled
memories, whether any documents exist at all. An override must carry a
one-sentence reason, because an unexplained override is indistinguishable from
a mistake. The override rate is a measurement in both directions — constant
overriding means the classifier is wrong, never overriding means the
Supervisor is not adding anything over the fixed map it replaced.

**#77 — "No agent is needed" is an explicit decision, not an empty list.**
`needs_agents` is its own field so that "I decided nothing is needed" and "I
failed to produce steps" cannot look the same in a trace. A greeting should
cost nothing, and it should be visible that it cost nothing deliberately.

**#78 — A Supervisor failure falls back to the intent map, labelled as a fallback.**
Failing the request would be worse. The plan records `source="map"`, so a
fallback is never counted as a routing decision the Supervisor made.

**#79 — Task actions are a typed contract rather than native tool calls.**
Both satisfy "the LLM only proposes", and the executor validates either
identically. The typed contract behaves the same across all four providers —
native tool calling varies in shape and reliability between them — and a
Pydantic model is directly testable without a provider in the loop.

**#80 — An agent failure must not take the request with it.**
`Agent.run` catches every exception, not only the two expected ones, and
returns an error outcome. The plan has other steps, and a partial result
reported honestly is worth more than a 500.

**#81 — Scenarios declare their routing.**
A scenario exists to test what the agents do, not which agents the Supervisor
happened to pick on that run. Routing accuracy is measured separately, as its
own metric, now that it is measurable at all.

## Phase 7 decisions

**#82 — A chained step takes its id from the executor's result, not the model.**
`set_reminder` needs the id of a task that does not exist until the create step
runs, so the agent cannot know it. The plan executor carries created ids
forward and substitutes one when the agent's `task_id` is not a real UUID. A
genuine UUID is always honoured, because the agent is shown the user's existing
tasks and may legitimately name one. The substitution is recorded in the trace
(`chained_from_earlier_step`), so a chained write is never indistinguishable
from one the model addressed itself.

**#83 — The Analysis agent is handed figures, never asked to compute them.**
`task_stats` runs in SQL before the agent is called and its output is placed in
the agent's context. A finding can then only restate a number the database
produced. Letting the agent count rows itself would make every statistic an
unverifiable assertion.

**#84 — Retrieval is skipped when the evidence is not in the documents.**
"How many open tasks do I have" was searching the document corpus because the
Analysis agent was unconditionally a retrieving agent. For task-data intents
the corpus cannot help, and retrieving anyway costs an embedding round-trip and
puts irrelevant passages in front of the agent. Found by a scenario, not by
inspection.

## Phase 8 decisions

**#85 — A failed state change is retried at most twice, and replay is safe.**
Stage 8 returns `retry` only when a state-changing tool failed to *execute*
(not when the validator rejected it: a schema error will fail identically on a
second attempt). The retry edge goes back to the agents node. This is safe
because the idempotency key is derived from the request and the step index, and
the audit log only claims a key on a successful execution — so a step that
already succeeded replays its stored result and a step that failed is free to
try again.

**#86 — `not_run` is not a pass, and the response node acts on the difference.**
A request whose verification was disabled by an ablation must stay
distinguishable from one that was checked and found sound; otherwise removing
the check would look like an improvement. The response node withholds a success
sentence only on an actual `fail`, and records which of the two reasons applied
(`withheld_for_grounding`, `withheld_for_read_back`) in the trace.

**#87 — The claim checker is lexical, and says so.**
It measures how much of a sentence's content appears in the passages cited.
That catches invention — a sentence with no basis in the retrieved text — and
cannot catch contradiction, because a negated sentence shares nearly every word
with the passage it contradicts. `make verify-eval` reports that case as a
*known miss* rather than counting it as a failure, so the limit is measured
rather than forgotten. Action read-back has no such limit: it compares a claim
against the stored row, which is why it is the strongest check in the system.

## Phase 9 decisions

**#88 — An empty routing plan with no override reason is a dropped request.**
Found by driving the UI, not by inspection: a local Supervisor answered "no
agents needed" to "when is the acceptance certificate due?", the plan had no
steps, and the user got "I was not able to produce an answer". Decision #77
already said that "no agent is needed" must be an explicit decision rather
than an empty list — so an empty plan carrying no `override_reason` is now
replaced from the intent map, and the trace records
`empty_plan_overridden`. A genuine no-agent intent such as `chitchat_or_other`
still maps to no steps, so the override cannot resurrect a request that really
needs nobody.

**#89 — The chat is not token-streamed, and that follows from verification.**
Stage 8 can withhold a drafted answer whose citations do not support it.
Streaming tokens as they are drafted would put exactly that text on screen
before the check that rejects it, so the response is rendered once it is
final. What the UI streams instead is the pipeline: the stage rail shows where
the request is while it runs, and the trace panel shows what each stage did
afterwards.

**#90 — The frontend never sends a user id.**
Every panel shows one user's own data and the server derives ownership from
the bearer token. The API client has no user-id parameter anywhere, so a bug
in the page cannot widen what a request can see.

## Phase 10 decisions

**#91 — The scenario suite is not the instrument for every ablation, and the
report says which.** Flipping an ablation flag and re-running the suite answers
one question: does the suite notice? For `single_agent` (1/11) and
`rule_intent` (5/11) it does, decisively. For long-term memory, short-term
context, verification and the retrieval threshold it does not — because answer
drafting is scripted so the suite stays deterministic, and a scripted agent can
reach the same outcome by a different route. Disabling the retrieval threshold
makes the Knowledge agent run where it would have been skipped, and with no
scripted answer it still declines, for the wrong reason. Reporting "11/11 under
every ablation" without that distinction would read as evidence none of these
components matter, which is not what was measured. `eval/results/ablations.md`
names, per ablation, the evaluation that *is* the right instrument.

**#92 — `docs/EVAL_REPORT.md` is generated, never written.** Every figure is
read from a committed `eval/results/*.json`. A number cannot drift from its
source because there is no second copy to drift. Where a result file is absent
the report says the evaluation has not been run and names the command, rather
than omitting the row — a silently missing number reads as a number that was
never bad.

**#93 — An entity label depends on the utterance, not the string.** The
end-to-end entity scenario first asserted `DOCUMENT_REF: lease.md` in a
*create task* request and failed. The tagger was right: in "add a task to
review lease.md" the span is the `TASK_TITLE`; `DOCUMENT_REF` is what the same
filename becomes in a question. The scenario now pins both, one per turn, and
says in its description that the difference is correct rather than
inconsistent.

**#94 — The tool validator is tested with a defect the agent contract allows.**
The first attempt scripted an out-of-enum task status, which `TaskProposal`
rejects before the tool validator ever sees it — a useful finding about where
the boundaries sit, but not a test of the validator. The scenario now sends a
relative phrase where an absolute timestamp belongs (`remind_at: "sometime
next week"`), which is valid at the agent boundary and invalid at the tool
boundary. That is also the defect that matters most: dates are normalised
deterministically and never computed by a model.

## Frontend design decisions

**#95 — The pipeline rail reports the request that just ran.**
Its own comment had promised that "once a request has run, each row gains its
latency, model and expandable payload", and it did not: the rail was a static
list of BUILT badges. It now folds the trace's events into one row per stage —
status, agent, and a latency bar scaled against the slowest stage. The bar
rather than the number is the point: a column of figures has to be read, a
column of bars shows the shape at a glance, which is how the Supervisor's
share of the latency became obvious. Stages that did not run are dimmed, not
hidden, so "skipped" stays distinguishable from "absent".

**#96 — Citations are rendered as structure, so the prose does not repeat them.**
The response text ends with a `Sources: …` line for clients that cannot render
structure. This one can, so it strips that line and renders the citations as
their own list, deduplicated by document and page: three chunks from one page
is one source to the reader, not three.

**#97 — A rejected token returns to the sign-in form.**
Clearing the token was not enough. The console kept rendering a signed-in
shell that could no longer load anything, leaving an error and no way back.
The API client now notifies listeners on a 401 and the app returns to the
form. Found by leaving a session open overnight and watching the token expire.

**#98 — The trace endpoint fills the fields its schema promised.**
`TraceResponse` declared `verification_report` and `routing_plan`, and the
endpoint never populated either, so the trace view could not show whether a
response had been checked — the one thing stage 8 exists to make visible.
Both are now rebuilt from what the stages recorded, with nothing inferred, and
the verify node's `"ok"` is mapped back to `"pass"` so the four-valued status
survives the round trip: `not_run` must never render as a pass.

**#99 — Both themes are reachable.**
The token file had always defined light and dark as designed palettes rather
than inversions, but nothing in the UI could select between them. A
three-state control (Auto / Light / Dark) now sits in the rail footer; Auto
stamps nothing and defers to `prefers-color-scheme`. A designed theme no one
can select is a theme that does not exist.

**#100 — Latency is reported per stage, not as one number.**
`make eval` reported a single end-to-end figure, which cannot distinguish a
slow model from a slow system — and the two have different fixes. Each turn
now records the trace's own per-stage timings and the summary reports mean,
p95 and share of a turn for each. The first run of it was informative in a way
the single number never was: under a scripted model the NLP layer is 76% of a
turn, and `route`, `agents` and `verify` are rounding errors. Shares are
averaged over every turn rather than over the turns a stage ran in, so they
are comparable across stages and sum to the turn.

**#101 — A live-model run is a separate file, not a separate harness.**
The evaluation report had an outstanding gap: reported latency was scripted
overhead, with no measurement of the real wait. Writing a second harness would
have meant two definitions of "the suite". Instead `--live` routes every model
call — agents, the NLP fallback leg and the sufficiency judge — to the
configured provider and skips scripting, and the identical scenarios run.
Results go to `eval/results/live.*`, never `latest.*`: the scripted run is
what gates a commit, and a live result is one provider on one day. For the
same reason a live run exits 0 even when scenarios fail — under a live model
the suite is measuring the model as well as the system, so a failure is a
finding to read rather than a broken build.

**#102 — The live run found a second way to drop a request, and it is recorded rather than patched.**
#88 added a guard: an empty routing plan with no override reason is replaced
from the intent map. The first live run (`make eval-live`) shows routing at
7/12 while intent stays at 7/7, and three of those misses are an empty plan
that the guard *allowed* — because the local Supervisor supplied a
plausible-sounding `override_reason` along with its wrong decision. The guard
is working as specified; the specification did not anticipate a confident
wrong reason.

Tightening it would mean deciding when to disbelieve an override reason, and
three observations from one 7B model is not enough to choose that rule — the
alternative error (ignoring a correct override) is what #77 exists to prevent.
What the run does establish is that the failure is diagnosable: the trace
already records `override_reason` and `agrees_with_intent` next to the intent
prior, so each case can be read rather than guessed at. The finding is in the
evaluation report under its own heading; the guard is unchanged.

The same run establishes the more useful half: `intent`, `entities`,
`clarification` and `tool_validation` score identically live and scripted.
The components built to be deterministic are deterministic with a real model
behind them, which is the claim the scripted suite could never test.

**#103 — A plan that contradicts itself is not a decision (supersedes the "unchanged" in #102).**
#102 declined to tighten the empty-plan guard because doing so seemed to mean
deciding when to disbelieve an override reason. Reading the traces again shows
a narrower rule that needs no such judgement. Every case #102 recorded had
`needs_agents: true` with an empty step list: the Supervisor said agents were
needed and then named none. That decision contradicts itself, so its override
reason cannot be about the plan it produced. The guard now treats it like a
broken contract and uses the intent map, recorded as
`empty_plan_overridden` with the reason "said agents were needed but named
none".

What #77 protects is untouched: `needs_agents: false` together with an
override reason is still an explicit, explained decision, and it stands.
`app/agents/supervisor.py::recover_empty_plan` holds both rules and is unit
tested on all four shapes. The route trace also records the plan's `source`
now, so `GET /traces/{id}` no longer shows a real Supervisor decision as
`"stub"`.

Measured with `make eval-live` (`ollama:qwen2.5:7b-instruct`): live scenarios
went from 6/11 to 8/11, and routing from 7/12 to 10/12. The scripted suite is
still 11/11. Of the three that still fail live, two come from a different
planning miss: for a document-derived task the Supervisor routes straight to
`task` and skips the `knowledge` step, so the task is created without its
source link. The third is the sufficiency judge declining an answerable
question (see the evaluation report, Section 4). Neither one is an empty plan.

**#104 — An undated task request looks in the documents first, decided deterministically.**
"Add a task to deliver the compliance report" names no deadline, and the
user's documents are the only place one can come from. The Supervisor's prompt
already asks for a knowledge-then-task plan for exactly this. After #103, the
remaining live failures were all the 7B Supervisor routing straight to `task`,
which created the task with no due date and no source link. Whether a request
carries a date is not a judgement: the temporal normaliser has already decided
it. So `ground_undated_task` adds a knowledge step in front of the first task
step when four things hold: the intent is `create_task`, no time expression
resolved, the user has documents, and no retrieving step already comes first.
A lookup that finds nothing costs one search; the task step still runs. The
trace records `lookup_added`. Measured with `make eval-live`: the two
document-to-task scenarios that failed after #103 both pass.

**#105 — A lookup that found nothing does not turn a completed action into a decline.**
Seen in the console after #104: "Added a task: Submit signed compliance form"
sat under a "Declined — no evidence" badge and above "I could not find
support…". The decline came from the added lookup, while the task had been
created (and, here, linked to its passage). `respond.is_declined` now counts a
turn as declined only when knowledge was insufficient *and* no state-changing
tool succeeded. The API's `declined` flag and the respond trace both use it,
so the two can no longer disagree.

**#106 — An explained "no agent needed" yields to a confident classifier.**
The second live run after #105 dropped "How many open tasks do I have?". The
classifier gave `analyse_tasks` at high confidence, and the Supervisor answered
`needs_agents: false` with an override reason, the shape #77 protects. "No agent"
exists for greetings and out-of-scope questions. When the classifier is at
least 0.75 confident (the threshold at which the hybrid classifier stops
consulting the model) that the request needs an agent, dropping it costs the
user the answer, while running an unneeded agent costs one call. Below that
confidence the explained decision still stands, and chitchat stays
agent-free however confident the classifier is.

**#107 — Relative reminders are computed in code, and a missing one is reported.**
"Remind me the day before" is date arithmetic anchored on a due date that only
exists once the task does, so neither the model (told never to calculate
dates) nor the normaliser can resolve it. Live, the Task agent omitted the
reminder in two of three runs, partly because its prompt said "one request is
usually one action". Now:
(1) the prompt asks for every requested action;
(2) `reminder_offset` parses "the day before", "N days/hours/weeks before",
and remind_at is computed from the due date the create step actually stored;
(3) if a reminder was requested but not proposed, it is proposed
deterministically (the executor still validates it; the trace marks it
`added_by: reminder_offset_rule`);
(4) if none could be set, the response says so. This is the synopsis's
"whether all requested subtasks were completed" check.
