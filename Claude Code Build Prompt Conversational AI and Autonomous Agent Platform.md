# Claude Code Build Prompt: Conversational AI and Autonomous Agent Platform

Paste everything below the line into Claude Code (or save it as `BUILD_PROMPT.md` in an empty repo and tell Claude Code to read it first).

---

# ROLE AND WORKING RULES

You are the lead engineer building a B.Tech minor project: a **modular conversational AI and autonomous-agent platform** that turns a natural-language instruction into a context-aware, grounded, verified, multi-step action. It is a functional proof of concept for an academic NLP course, built by two students. It must be correct, explainable and measurable, not a production system.

Working rules:

1. **Read this whole document before writing code.** Then reply with (a) a short repo plan, (b) your answers or proposed defaults for the items in "Open decisions", and (c) any contradictions you found. Wait for my go-ahead before Phase 0.
2. **Work one phase at a time.** Each phase has deliverables and an exit gate. Do not start the next phase until the gate passes and I confirm.
3. **Every phase ships with tests and eval hooks.** No feature is done without at least one automated test and, where relevant, a scenario or metric in the eval harness.
4. **Never fabricate results.** Metrics, latencies and accuracy numbers in reports must come from real runs of the harness. If something was not measured, say so. If a dataset is synthetic, label it synthetic in every report.
5. **Prefer simple and honest over impressive.** If a component is a thin wrapper, call it that in the docs. Do not claim capabilities the code does not have.
6. **Ask when a decision is genuinely open**, otherwise take the default listed here and record it in `docs/DECISIONS.md` with a one-line reason.
7. Commit small and often with clear messages. Keep `README.md`, `docs/ARCHITECTURE.md` and `docs/DECISIONS.md` current as you go.

---

# 1. PROJECT CONTEXT

**Title:** Advanced Natural Language Processing for Conversational AI and Autonomous Agent Application.

**Core flow for every meaningful request:**

Natural Language Input → NLP Understanding → Context/Memory → Intent and Task Analysis → Retrieval/Reasoning → Agent Planning → Tool Selection → Multi-Step Execution → Verification → Context-Aware Response

**Central contribution:** move from a passive responder to a tool-using assistant by combining, in one architecture: conversational memory, grounded RAG, supervisor-coordinated agents, controlled tool calling, and explicit verification, and then **evaluating these together** on realistic multi-step scenarios instead of in isolation.

**Problems addressed:**

- Context and references across turns are poorly retained, so follow-ups are misread.
- Retrieval and task execution live in separate systems.
- Systems act without checking that the action succeeded, that the answer is supported by evidence, or that the instruction was ambiguous.

**Out of scope (enforce in code and docs):** unrestricted access to external systems, fully autonomous financial/legal/medical decisions, training a foundation model from scratch, native mobile apps, unrestricted code execution by the LLM.

---

# 2. LOCKED DESIGN DECISIONS

These are settled. Do not relitigate them; implement them.

**D1. Anchor use case: document + task assistant.** The user uploads documents, asks questions about them, extracts facts such as deadlines, compares documents, and creates tasks and reminders from what was found. This single flow exercises NLP, RAG, memory, tool calling and verification together. The other use cases from the synopsis (research assistant, data-analysis assistant, workflow automation) are *not built*; the docs may say only that the architecture could support them.

**D2. Real agents.** The Supervisor, Knowledge, Task, Analysis and Verification agents are **separate agents**, each with its own system prompt, its own tool allowlist, its own typed input/output contract and its own state slice, implemented as separate LangGraph nodes or subgraphs that communicate through typed messages in shared graph state. Each agent makes its own LLM call(s). The model for each agent is configurable per agent so cheap agents can use a smaller model. An agent must be unable to call a tool outside its allowlist (enforced in code, not just in the prompt).

**D3. Increased NLP depth.** The NLP layer is a real, measured component, not "ask the LLM for JSON". It includes a labelled dataset, classical and transformer baselines, a fine-tuned intent classifier, a fine-tuned entity tagger, deterministic temporal normalisation, reference resolution, and ambiguity detection, all compared against an LLM few-shot baseline (details in Section 5).

**D4. Tools are few, deterministic and auditable.** The LLM only *proposes* a tool call. A validator checks it against a Pydantic schema and the user's permissions, and deterministic Python executes it. The LLM never writes to the database directly. Use the project's own Postgres tables, not external APIs.

**D5. One datastore.** PostgreSQL with pgvector for relational data, embeddings and (optionally) full-text search. No FAISS.

**D6. Verification is split in two.** *Action verification* is deterministic (read the row back and compare). *Grounding verification* checks that each claim in an answer is supported by retrieved chunks. Never use an LLM to verify something a database query can verify.

**D7. Controlled long-term memory.** Long-term memory is written only through an explicit write policy (Section 6), with provenance, and is user-viewable and deletable.

**D8. Evaluation harness from day one.** A thin end-to-end slice and the eval harness are built in the first phases. Every later phase adds scenarios and metrics. The final phase runs ablations.

**D9. Language and framework:** Python 3.11+, FastAPI, LangGraph for orchestration, Pydantic v2 for all schemas, PostgreSQL 16 + pgvector, React (Vite + TypeScript) frontend, Docker Compose for deployment.

---

# 3. OPEN DECISIONS (ask me, propose a default)

| Item | Default if I don't answer |
| --- | --- |
| LLM provider for agents | Hosted API behind a provider-agnostic interface (`LLMClient`) with tool calling and structured output; config via env vars; a `FakeLLM` for tests |
| Embedding model | Local sentence-transformers model (small, e.g. a MiniLM or BGE-small class model), configurable |
| Fine-tuning compute | CPU-feasible: DistilBERT-class models and a small dataset, with a notebook/script that also runs on a free GPU |
| Reminder delivery | In-app notification plus a reminders table polled by a scheduler (APScheduler); no email/SMS |
| Auth | JWT with email + password, per-user data isolation |

Do not hard-code a provider anywhere outside the `LLMClient` implementation.

---

# 4. ARCHITECTURE

## 4.1 Layers

Keep deterministic application logic (data, tools, retrieval, verification of actions) separate from the LLM-driven planning layer (NLP understanding and agents).

| Layer | Responsibility |
| --- | --- |
| User Interaction | Chat UI, document upload, task panel, trace panel, clarification prompts |
| NLP Processing | Intent, entities, temporal normalisation, reference resolution, ambiguity detection |
| Conversational Memory | Short-term state plus controlled long-term memory |
| Knowledge / RAG | Ingestion, chunking, embeddings, retrieval, grounded context construction |
| Agent Orchestration | Supervisor routes to specialised agents |
| Tool / Function Calling | Agents propose; validators and deterministic functions execute |
| Workflow Execution | Decompose multi-step instructions into an ordered plan and execute it |
| Verification and Recovery | Action verification, grounding verification, retry or clarify |
| Response Generation | Grounded, context-aware answer that states uncertainty when relevant |

## 4.2 Agents (all real, all separate)

| Agent | Role | Allowed tools | Output contract |
| --- | --- | --- | --- |
| Supervisor | Reads the NLP analysis and memory, decides which agent(s) run and in what order, never forces every agent onto every query, asks for clarification when ambiguity is high | none (routing only) | `RoutingPlan` (ordered steps, agent per step, rationale) |
| Knowledge | Retrieves chunks and builds grounded context; answers document questions; declines when evidence is insufficient | `search_documents` | `KnowledgeResult` (answer draft, cited chunk ids, evidence sufficiency flag) |
| Task | Plans and proposes state-changing actions | `create_task`, `update_task`, `list_tasks`, `set_reminder` | `ToolProposal[]` then `ToolResult[]` |
| Analysis | Compares documents, summarises, and computes statistics over retrieved text and the user's task data | `search_documents`, `compare_documents`, `task_stats` | `AnalysisResult` (structured findings with cited chunk ids) |
| Verification | Runs action verification and grounding verification; decides pass, retry, or clarify | `read_back_task`, `read_back_reminder`, grounding checker | `VerificationReport` |

Notes:

- The Analysis agent works on **concrete data**: chunks from one or two uploaded documents and the user's own task table. It does not execute arbitrary code. `compare_documents` retrieves aligned sections from two documents and returns them for the agent to diff; `task_stats` is a fixed set of parameterised SQL aggregates.
- The Supervisor receives the fine-tuned intent classifier's output and confidence as a *prior*, and may override it with a recorded reason. Log every override; it is a useful evaluation signal.
- Agent-to-agent messages are typed Pydantic models. Free-text hand-offs are not allowed.

## 4.3 Shared graph state

Define a single `AgentState` Pydantic model containing at least: `request_id`, `user_id`, `session_id`, `raw_input`, `nlp_analysis`, `short_term_context`, `retrieved_long_term_memories`, `routing_plan`, `plan_step_index`, `knowledge_result`, `analysis_result`, `tool_proposals`, `tool_results`, `verification_report`, `retry_count`, `clarification_question`, `final_response`, and a `trace` list. Every node appends a trace event (agent, input summary, output summary, latency ms, token counts, model name).

## 4.4 Request lifecycle

1. NLP layer analyses the input (Section 5) and produces `NLPAnalysis`.
2. If ambiguity is high or a required slot is missing, short-circuit to a clarification question.
3. Memory layer assembles short-term context and retrieves relevant long-term memories.
4. Supervisor produces a `RoutingPlan`.
5. Agents execute the plan steps in order. Tool proposals pass through the validator, then the deterministic executor.
6. Verification agent checks actions (read-back) and answers (grounding).
7. On failure: retry at most twice with the failure reason fed back, then ask for clarification or report honestly that it could not complete.
8. Response generation produces the final answer with citations and an explicit statement of uncertainty where relevant.
9. Memory write step runs under the write policy (Section 6). The full trace is persisted.

**End-to-end example to implement as a scenario:** user earlier mentions "the report is due on the 14th", then says "Can you create a reminder for it?". The NLP layer resolves "it" to the report deadline; the Supervisor routes to the Task agent; the Task agent proposes `set_reminder`; a deterministic function executes it; the Verification agent reads the row back and confirms the due time and linkage; the response confirms it in context.

---

# 5. NLP LAYER (DEEP IMPLEMENTATION)

Goal: a measurable NLP component that justifies an NLP course project. Everything below must be reproducible from scripts in `nlp/`.

## 5.1 Intent taxonomy

Start with about 8 to 10 intents, and finalise with me before labelling data. Proposed: `ask_document_question`, `extract_information`, `compare_documents`, `summarise`, `create_task`, `update_task`, `list_tasks`, `set_reminder`, `multi_step_request`, `chitchat_or_other`, `needs_clarification`.

## 5.2 Entity types

Proposed BIO tags: `DOCUMENT_REF`, `TASK_TITLE`, `DATE_TIME_EXPR`, `PRIORITY`, `STATUS`, `PERSON`, `REFERENCE_PRONOUN` (it, that, this, the previous one). Finalise with me before labelling.

## 5.3 Dataset

- Build `nlp/data/` with train, validation and test splits (stratified by intent, test set frozen and never used for tuning).
- Generate candidates with the LLM from templates and persona/style variation, then **hand-review a meaningful sample** and fix labels. Include multi-turn examples with follow-ups and pronoun references, ambiguous instructions, typos and informal phrasing, and out-of-scope inputs.
- Target at least several hundred labelled single-turn examples and a separate set of labelled multi-turn dialogues for reference resolution. Report the real counts.
- Record in a dataset card (`nlp/DATASET_CARD.md`) how the data was produced, what was hand-verified, and the limits. State clearly that it is synthetic plus hand-checked, not real user data.

## 5.4 Models and baselines (compare all of these)

**Intent classification**

1. Rule/keyword baseline.
2. TF-IDF + logistic regression.
3. LLM few-shot (through `LLMClient`, structured output).
4. **Fine-tuned DistilBERT-class classifier** (Hugging Face Transformers).
5. **Hybrid:** the fine-tuned model decides when its confidence is above a threshold; otherwise fall back to the LLM. Tune the threshold on validation data only.

**Entity extraction**

1. Regex/rule baseline.
2. spaCy pipeline (blank or small model with a trained NER component).
3. LLM few-shot.
4. **Fine-tuned token-classification model** (DistilBERT-class).

**Temporal understanding:** a deterministic normaliser (for example `dateparser` plus custom rules) that converts expressions such as "the 14th", "next Friday" and "tomorrow evening" into absolute timestamps using the session's timezone and a reference "now". The LLM must not do date arithmetic. Test with a table-driven test file including edge cases (month boundaries, "next" vs "this", ambiguous day-of-month).

**Reference resolution:** resolve pronouns and elliptical follow-ups using short-term memory. Implement (a) a rule-based resolver using the most recent compatible entity, and (b) an LLM rewrite step that outputs a self-contained query. Evaluate both on the multi-turn set (resolution accuracy). The rewritten standalone query is also what goes to retrieval.

**Ambiguity detection:** combine (a) classifier confidence/entropy, (b) required-slot checks per intent (for example `set_reminder` needs a target and a resolvable time), and (c) unresolved references. Output an `ambiguity_score`, the missing slots, and a candidate clarification question. Evaluate on a labelled ambiguous-vs-clear set (precision, recall).

## 5.5 NLP outputs and evaluation

`NLPAnalysis` contains: intent, intent confidence, entities with spans, normalised times, resolved standalone query, unresolved references, ambiguity score, missing slots.

Report: accuracy and macro-F1 per intent classifier, confusion matrix, entity-level precision/recall/F1 (seqeval), temporal normalisation accuracy, reference-resolution accuracy, ambiguity precision/recall, per-component latency, and a written **error analysis** of the top failure categories with examples. Save results as machine-readable files in `eval/results/` and render them in the report.

---

# 6. MEMORY

**Short-term:** sliding window of the last N turns plus a running summary of older turns (summarisation step is its own prompt and is tested). Also tracks "salient entities" (last mentioned document, task, deadline) for reference resolution.

**Long-term (selective, controlled):**

- Table `long_term_memories` with: id, user\_id, content, type (`preference` | `fact`), embedding, source\_session\_id, source\_turn\_id, confidence, created\_at, last\_used\_at.
- **Write policy:** only information the **user explicitly stated** about themselves, their preferences or their projects; never assistant-generated claims, never document content, never credentials or secrets. A separate extraction step proposes memories; a deterministic filter checks type, length, secret patterns and duplicates against existing memories; surviving items are stored with provenance.
- Retrieval: embedding similarity with a threshold and a small top-k, injected into context as clearly delimited data.
- User controls: list, delete, and "forget everything" endpoints, and a memory panel in the UI.
- Evaluate memory write precision/recall on a labelled dialogue set (what should and should not be stored) and the effect of memory on task success in ablations.

---

# 7. RAG

- **Ingestion:** PDF, DOCX and TXT/Markdown. Extract text with page numbers preserved. Store original file, document row and chunk rows.
- **Chunking:** configurable size and overlap (start with a few hundred tokens and modest overlap, then tune on the retrieval eval). Keep section headings in chunk metadata.
- **Embeddings:** local model behind an `Embedder` interface, vectors in pgvector with an HNSW or IVFFlat index.
- **Retrieval:** vector search, optionally combined with Postgres full-text search, optionally followed by a cross-encoder rerank. Make each stage switchable by config so it can be ablated.
- **Insufficient-evidence behaviour:** a similarity threshold (and an LLM sufficiency judgement as a second signal) decides whether evidence is enough. If not, the system says it could not find support and asks a clarifying question or declines, instead of answering. This threshold is the main hallucination control; tune it on validation queries.
- **Citations:** every factual claim in a document answer carries chunk ids, shown in the UI with document name and page.
- **Prompt-injection hygiene:** retrieved text is wrapped as untrusted data; instructions found inside documents are never executed or followed by agents. Add test cases with a document that contains "ignore previous instructions" style text.
- **Eval set:** hand-built questions per sample document with the gold chunk(s), for Precision@K and Recall@K, plus held-out Q&A pairs for answer relevance, groundedness and unsupported-answer rate.

---

# 8. TOOLS

Implement exactly these tools first. Add nothing else until the project is otherwise complete.

| Tool | Effect |
| --- | --- |
| `create_task(title, due_at?, priority?, source_document_id?, source_chunk_id?, notes?)` | Insert task |
| `update_task(task_id, fields)` | Update allowed fields only |
| `list_tasks(filters)` | Read tasks (read-only) |
| `set_reminder(task_id, remind_at)` | Insert reminder linked to a task |
| `search_documents(query, document_ids?, k)` | Read-only retrieval |
| `compare_documents(doc_a, doc_b, aspect?)` | Read-only aligned retrieval |
| `task_stats(metric, filters)` | Fixed parameterised aggregates, read-only |

Rules for every tool:

- Pydantic input and output schemas; strict validation; reject unknown fields.
- Every call is scoped by `user_id` from the auth token, never from model output.
- State-changing tools take an idempotency key so a retry cannot create duplicates.
- Every call is written to `tool_audit_log` (proposal, validation result, executed args, result, timestamps).
- Per-agent allowlist enforced in the executor.
- Destructive actions (deleting, bulk updates) are out of scope for the MVP; if added later they require explicit user confirmation in the UI.

---

# 9. VERIFICATION AND RECOVERY

**Action verification (deterministic):** after any state-changing tool, read the row back and compare to the intended values (title, due time, linkage, user). Report pass or the specific mismatch.

**Grounding verification:** for document-based answers, split the draft answer into atomic claims; for each claim check support against the cited chunks. Implement two checkers behind one interface and compare them: (a) an LLM judge with a strict rubric, and (b) an NLI/cross-encoder entailment model. Output a per-claim verdict and an overall grounded flag.

**Recovery policy:** at most two retries. A retry feeds the exact failure reason back to the responsible agent. After that, ask for clarification or return an honest partial result that says what was and was not done. Never claim success without a passing verification report.

**Verification metric:** detection rate on a set of deliberately injected failures (tool returning wrong values, unsupported claims, missing evidence).

---

# 10. DATA MODEL (minimum)

Tables: `users`, `sessions`, `messages`, `documents`, `chunks` (with vector column), `tasks`, `reminders`, `long_term_memories`, `tool_audit_log`, `traces`, `eval_runs`. Use SQLAlchemy 2.x + Alembic migrations. All user-owned rows carry `user_id` and are filtered by it in every query.

---

# 11. API AND FRONTEND

**Endpoints (FastAPI, JWT-protected except auth):** register/login; create session; `POST /chat` (supports streaming); upload/list/delete documents; list/update tasks; list reminders; list/delete memories; `GET /traces/{request_id}`; health check.

**Frontend (React + Vite + TypeScript):**

- Chat view with streaming and citations.
- Document upload and list.
- Task and reminder panel.
- Memory panel.
- **Trace panel** per response showing NLP analysis, routing plan, agent steps, tool calls with results, retrieved chunks with scores, and the verification report. Transparency about "what it did and why" is a project goal.
- Clear clarification-question UI.

Keep the UI functional and clean. Do not spend effort on visual polish before evaluation is done.

---

# 12. EVALUATION HARNESS

Lives in `eval/`, runnable with one command, outputs JSON and a Markdown report.

**Scenario file format (YAML):** id, description, preloaded documents, ordered user turns, expected intent per turn, expected entities, expected agents routed, expected tool calls and arguments, expected final database state, expected grounding behaviour (answer or decline), and tags.

**Metrics (matches the synopsis):**

| Metric | What it measures |
| --- | --- |
| NLP performance | Intent accuracy/macro-F1, entity F1, temporal and reference-resolution accuracy, ambiguity precision/recall |
| Retrieval quality | Precision@K, Recall@K |
| RAG answer quality | Relevance, groundedness, unsupported-answer rate on held-out Q&A |
| Agent/tool execution | Correct agent routing, correct tool selection, correct parameters |
| Workflow success rate | Share of multi-step scenarios completed correctly end to end (final DB state matches) |
| Verification and latency | Failure-detection rate on injected failures; end-to-end and per-stage latency (p50, p95), token usage |

**Ablations (final phase, all driven by config flags):**

1. Full system.
2. No long-term memory.
3. No short-term context or reference resolution.
4. No verification (agents' outputs returned unchecked).
5. No retrieval threshold (always answer).
6. Single-agent baseline (one LLM with all tools, no supervisor) versus the multi-agent system.
7. NLP variants: LLM-only versus fine-tuned versus hybrid intent/entity models.

Run each ablation on the same scenarios and report differences honestly, including cases where a component did **not** help. Use a fixed seed and record model names, versions and config in each run. Repeat LLM-dependent runs more than once and report variance if non-deterministic.

**Tests:** pytest unit tests for tools, validators, normaliser, chunker, memory write policy; integration tests with `FakeLLM` and recorded fixtures so CI needs no API key; a small number of live-LLM smoke tests behind a marker.

---

# 13. REPOSITORY LAYOUT (propose changes if you see a reason)

```
repo/
  backend/
    app/
      api/            # FastAPI routers, auth, schemas
      core/           # config, logging, LLMClient, Embedder interfaces
      nlp/            # inference wrappers for trained models, normaliser, resolver, ambiguity
      memory/         # short-term, long-term, write policy
      rag/            # ingestion, chunking, retrieval, sufficiency
      agents/         # supervisor, knowledge, task, analysis, verification
      tools/          # tool schemas, validators, executor, audit
      verification/   # action and grounding checkers
      graph/          # LangGraph wiring, AgentState
      db/             # models, migrations, repositories
    tests/
  nlp/                # dataset, training scripts, baselines, DATASET_CARD.md
  eval/               # scenarios, metrics, runner, ablations, results/
  frontend/
  docs/               # ARCHITECTURE.md, DECISIONS.md, EVAL_REPORT.md
  docker-compose.yml
  README.md
```

---

# 14. BUILD PHASES

Complete each phase's exit gate before moving on. Stop and summarise after each phase.

**Phase 0: Foundations.** Repo skeleton, Docker Compose (API, Postgres + pgvector, frontend), config management, `LLMClient` and `Embedder` interfaces with a real implementation and `FakeLLM`, structured logging, CI running lint and tests, DB migrations for core tables, and `docs/DECISIONS.md` seeded with the locked decisions. *Gate:* `docker compose up` works; health check passes; tests run green.

**Phase 1: Thin end-to-end slice and eval harness v0.** Auth, session and chat endpoint; minimal ingestion of one document type; basic retrieval; one tool (`create_task`) with validator, executor and audit log; trivial single-path response; trace persistence; eval runner that executes 5 to 8 YAML scenarios and prints metrics. *Gate:* upload a document, ask a question, create a task from it, and see the whole run in a trace and in an eval report.

**Phase 2: NLP dataset and baselines.** Finalise intent and entity schemas with me, build the dataset and dataset card, implement the rule, TF-IDF and LLM few-shot baselines, and the evaluation scripts. *Gate:* baseline numbers produced by scripts, with a confusion matrix and initial error analysis.

**Phase 3: Fine-tuned NLP models and NLP layer integration.** Fine-tune the intent classifier and entity tagger, implement the hybrid fallback, the temporal normaliser, reference resolver, ambiguity detector, and `NLPAnalysis`; wire the layer into the request lifecycle with short-circuit clarification. *Gate:* fine-tuned vs baseline comparison table; temporal and reference tests passing; ambiguity precision/recall measured.

**Phase 4: Full RAG.** Complete ingestion for PDF/DOCX/TXT, tuned chunking, pgvector index, optional hybrid search and rerank, sufficiency threshold, citations, prompt-injection tests, and retrieval eval set. *Gate:* Precision@K, Recall@K and unsupported-answer rate reported; decline behaviour demonstrated.

**Phase 5: Memory.** Short-term window plus summary, salient-entity tracking, long-term memory with the write policy, retrieval, management endpoints and UI panel. *Gate:* write-policy tests pass; memory eval measured; user can view and delete memories.

**Phase 6: Real agents and orchestration.** Implement the five separate agents with their prompts, tool allowlists, typed contracts and per-agent model config; Supervisor routing using the NLP prior; LangGraph wiring; routing-override logging. *Gate:* agent routing and allowlist-enforcement tests pass; routing accuracy measured; trace shows each agent's step.

**Phase 7: Full tool layer and multi-step workflows.** Remaining tools, idempotency, plan decomposition for multi-step instructions, `compare_documents` and `task_stats`, and the Analysis agent on concrete data. *Gate:* multi-step scenarios (for example find the deadline in a document, create a task, set a reminder) pass end to end with correct final DB state.

**Phase 8: Verification and recovery.** Action read-back verification, both grounding checkers, retry and clarification policy, injected-failure test set. *Gate:* failure-detection rate measured; no success message is ever produced without a passing verification report (test this).

**Phase 9: Frontend completion.** Streaming chat, citations, task/reminder panel, memory panel, trace panel, clarification UI, and basic error states. *Gate:* a full demo scenario runs through the UI with the trace visible.

**Phase 10: Evaluation, ablations and report.** Expand scenarios to a realistic set, run every ablation, generate `docs/EVAL_REPORT.md` with tables, error analysis, limitations and an honest discussion of where components did or did not help; finalise README, architecture doc and demo script. *Gate:* one command reproduces every reported number.

---

# 15. NON-FUNCTIONAL REQUIREMENTS

- **Safety:** per-user data isolation tested; upload type and size limits; rate limiting on chat; secrets only via environment variables; no raw LLM output ever executed as code or SQL.
- **Explainability:** every response is reconstructible from its trace.
- **Cost control:** log token usage per agent and per request; cache embeddings; allow a cheaper model per agent.
- **Reproducibility:** pinned dependencies, seeds, and recorded model versions.
- **Documentation:** each module has a short docstring explaining its role in the lifecycle; the README has setup, run, test and eval commands.

---

# 16. DEFINITION OF DONE

- All phase gates passed.
- One command starts the whole system; one command runs the full evaluation.
- Every metric in Section 12 is reported from real runs with the dataset limitations stated.
- The ablation table exists and is discussed honestly.
- The documentation does not claim anything the code does not do.

---

# FIRST ACTION

Acknowledge, then reply with: the repo plan, your proposed answers for Section 3, any contradictions or risks you see in this spec, and the exact list of intents and entity types you propose for Phase 2. Do not write code until I confirm.
