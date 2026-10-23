# Demo script

Twelve minutes, one browser tab, no slides. Every claim it makes is one the
trace panel can be opened on.

## Before the room

```bash
make db-start          # userspace PostgreSQL on :5433, no sudo
make up                # database, API and frontend together; Ctrl-C stops all
```

Check `http://localhost:5173` loads and the **System status** panel is green on
all three components. If **Language models** is degraded the demo still runs —
the status panel says which provider is missing — but drafting will fall back
and answers will be slower.

Have ready:

- `eval/fixtures/` or any PDF/Markdown with a dated obligation in it. A vendor
  notice or a lease works; the point is a deadline buried in prose.
- A second, similar document if you want to show comparison.

Create a throwaway account on first run. Documents, tasks and memories are
scoped to the account, and the server derives ownership from the bearer token,
so a fresh account gives a clean stage.

## 1 · What the system is (1 min)

> "This is not a chatbot. It takes an instruction, finds the evidence in your
> own documents, and then performs a real action that stays linked to that
> evidence."

Show the **pipeline rail** on the right: ten stages, each one traceable. Say
that the model plans and drafts, and that every state change is performed by
validated application code — never by the model.

## 2 · Grounded answer with citations (2 min)

Upload the document in **Documents**. It is chunked and embedded on upload.

In **Chat**, ask the question whose answer is in the document:

> *"When is the signed acceptance certificate due?"*

Point at the citation under the answer. Then open **Inspect trace** and walk
three rows:

- `nlp` — the intent and confidence, from a fine-tuned classifier, not a prompt.
- `tools` — `search_documents` returned *n* chunks, `sufficient=True`.
- `verify` — the claim was checked against the passages it cited.

## 3 · The refusal (2 min)

This is the part worth dwelling on. Ask something the document cannot answer
but that *sounds* like it belongs to it:

> *"What does the uploaded file say about Kubernetes autoscaling?"*

The system declines. Open the trace and show the sufficiency decision.

> "Without this check the system answered **every** unanswerable question in
> our evaluation set — a rate of 1.000. With it, zero. That is the single
> largest effect we measured, and it is not free: it also withholds about one
> in five questions it could have answered."

## 4 · An action, linked to its evidence (3 min)

> *"Add a task to submit the signed acceptance certificate and remind me the
> day before."*

Open **Tasks & reminders**: the task is there, flagged as coming from a
document. Then open the trace and show two things:

- The reminder's `task_id` was **chained from the create step's result**. The
  agent could not have known that id — the task did not exist when it proposed.
- `verify` read the row back before the response claimed success.

If you want the sharper version: note that the response node will not say
"done" unless that read-back passed.

## 5 · Ambiguity, not guessing (1 min)

> *"Add a task about the compliance report."*

No title was given, so the system asks instead of inventing one. Earlier
versions invented a title from the raw text and relied on the validator to
reject it; asking is better than proposing something the user did not say.

## 6 · The boundary (2 min)

Open **Memory**. Everything stored is visible and deletable. Say that the write
policy is deterministic rules, not the model's judgement, and that across five
runs it stored **none** of the three planted credentials.

Then, back in the trace, point at the **Tool calls** table: every proposal is
recorded with whether it was accepted or rejected — rejections included.

## 7 · What is not finished (1 min)

Say it plainly; it is the most credible minute of the demo.

- The claim checker is lexical. It catches invention, not contradiction. A
  sentence that negates its source shares nearly all of its words.
- End-to-end latency is measured with a scripted model, so it is system
  overhead, not inference.
- The intent comparison is indicative, not conclusive: the fine-tuned model
  beats the keyword baseline on three of five dataset seeds.

## If something breaks

| Symptom | Cause | Fix |
| --- | --- | --- |
| Every answer declines | No embedder | `uv sync --extra ml`, restart the API |
| `database` down in status | Cluster stopped | `make db-start` |
| Answers take 60s+ | Local model cold | Warm it once before the room |
| Scenario suite skips tests | Database down | `make db-start` then `make eval` |

## Reproducing the numbers

```bash
make eval          # the eleven end-to-end scenarios
make eval-all      # every number in docs/EVAL_REPORT.md (slow; retrains models)
```
