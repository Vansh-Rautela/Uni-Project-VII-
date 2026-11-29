# API reference

Fourteen endpoints. The interactive schema is at
<http://localhost:8000/docs>; this document explains the parts the schema
cannot — what each endpoint is *for*, what it refuses, and why.

## Conventions

**Authentication.** Every endpoint except `/health`, `/auth/register` and
`/auth/login` requires `Authorization: Bearer <token>`. Tokens are HS256 JWTs
valid for 12 hours (`jwt_access_ttl_minutes`).

**Ownership is never a parameter.** No request body or query string anywhere in
this API accepts a user id. The server derives the owner from the token and
filters every query by it, so a bug in a client cannot widen what a request can
see. The same rule binds the agents: a tool call that tries to set `user_id` is
rejected by the validator before it executes (`ValidationFailure.IDENTITY_FIELD`).

**Errors.** FastAPI returns `{"detail": ...}` — a string for application
errors, a list of field errors for 422 validation failures. Clients should
render both; rendering only the status code makes a form unfixable.

| Status | Meaning here |
| --- | --- |
| 401 | Token missing, malformed, expired, or signed with a different key |
| 404 | The row exists for nobody, or exists for another user — the two are deliberately indistinguishable |
| 409 | Email already registered |
| 415 | Upload type not in the allowed suffix list |
| 422 | Request body failed schema validation |
| 503 | A required component is unavailable (for example no embedder is loaded) |

A 404 for "belongs to someone else" is intentional. Distinguishing it from
"does not exist" would confirm the existence of another user's row.

---

## Health

### `GET /health`

Open. Reports each component separately and never collapses a partial state
into a single failure — a missing hosted-provider credential is a *working
local configuration*, not an outage.

```json
{
  "status": "ok",
  "version": "0.1.0",
  "components": {
    "database": { "status": "ok", "info": { "pgvector": "0.8.1", "migration": "d2ee58bd5897" } },
    "embedder": { "status": "ok", "info": { "name": "sentence-transformers:BAAI/bge-small-en-v1.5", "dim": 384 } },
    "llm":      { "status": "ok", "info": { "routes": { "supervisor": "ollama:qwen2.5:7b-instruct" } } }
  }
}
```

`status` is `ok`, `degraded` or `down`. The process starts even when the
embedder is missing: auth, tasks and the tool layer all work without it, and
this endpoint says so rather than the server refusing to boot.

---

## Authentication

### `POST /auth/register` → 201

```json
{ "email": "you@example.com", "password": "at-least-8-chars", "timezone": "Asia/Kolkata" }
```

Returns `{ "access_token", "token_type", "user_id", "email" }`.
`409` if the email is taken. The timezone matters: it is what the temporal
normaliser resolves "next Friday" against.

### `POST /auth/login` → 200

Same response shape. `401` on either a wrong password or an unknown account —
the two must not be distinguishable, or the endpoint becomes an account
oracle.

---

## Chat

### `POST /chat` → 200

The whole system behind one endpoint.

```json
{ "message": "Add a task for the deadline in the vendor notice.", "session_id": null }
```

Omitting `session_id` opens a new conversation; the reply carries the id to
continue with.

```json
{
  "request_id": "611ffeb599bf4f59ac3ea43263bf713e",
  "session_id": "…",
  "response": "Added a task: \"Submit the signed acceptance certificate\".",
  "citations": [{ "chunk_id": "…", "document_name": "notice.md", "page_number": 1, "score": 0.81 }],
  "clarification_question": null,
  "declined": false,
  "trace_url": "/traces/611ffeb599bf4f59ac3ea43263bf713e"
}
```

Three outcomes a client must handle distinctly, because they mean different
things:

| Field | Meaning |
| --- | --- |
| `clarification_question` non-null | The request was under-specified. **Nothing was written.** Ask the user and resend. |
| `declined: true` | The corpus did not support an answer. This is a correct outcome, not an error. |
| otherwise | An answer, an action, or both — and `citations` carries the evidence. |

The response is not streamed. Stage 8 can withhold a drafted answer whose
citations do not support it, and streaming tokens as they are drafted would put
exactly that text on screen before the check that rejects it (DECISIONS #89).

Latency is dominated by the language model. On a local 7B model a grounded
answer takes roughly 10–12 s end to end, of which the deterministic stages are
single-digit milliseconds.

### `POST /sessions` → 201 · `GET /sessions` → 200

Open a conversation explicitly, or list the user's conversations.

### `GET /traces/{request_id}` → 200

The reason the rest of the API can be trusted: a stage-by-stage record of one
request.

```json
{
  "request_id": "…",
  "raw_input": "the resolved standalone query",
  "final_response": "…",
  "verification_report": { "status": "pass", "action_checks": [], "grounded": true, "detail": "…" },
  "routing_plan": { "steps": [...], "rationale": "…", "source": "map" },
  "events": [{ "stage": "nlp", "agent": null, "status": "ok", "summary": "…", "latency_ms": 14.0, "detail": {} }],
  "tool_calls": [{ "tool": "search_documents", "agent": "knowledge", "validation_ok": true, "…": "…" }],
  "total_latency_ms": 11002.0,
  "total_input_tokens": 510,
  "total_output_tokens": 60
}
```

`verification_report.status` is four-valued and `not_run` is **not** a pass —
it means verification was disabled by an ablation. A client that renders
`not_run` as success defeats the stage.

`tool_calls` comes from the audit log and includes **rejected** proposals, with
`validation_ok: false` and the reason. A validator that blocks a bad call is a
result worth seeing.

---

## Documents

### `POST /documents` → 201

`multipart/form-data` with one `file`. Allowed: `.pdf`, `.docx`, `.txt`,
`.md`, `.markdown`. Maximum 20 MB.

Returns `{ "document": {...}, "chunks": 12 }`. Ingestion is synchronous:
parse → reflow → chunk at 320 tokens with 64 overlap → embed → index. Page
numbers and section headings survive chunking, which is what lets an answer
cite a page.

`415` for a suffix outside the list, `400` for a file that cannot be parsed,
`503` when no embedder is loaded.

### `GET /documents` → 200 · `DELETE /documents/{id}` → 204

Deleting a document cascades to its chunks. A task created from that document
keeps its `source_document_id`, which then points at a deleted row — the task
is still a real task, and losing it because its evidence was deleted would be
worse than a dangling reference.

---

## Tasks

### `GET /tasks` → 200

Tasks are created by the **agents**, not by this API. There is no
`POST /tasks`, and that is deliberate: a task is the outcome of a validated
tool call with an audit record, and a second, unaudited path to the same table
would make the audit log incomplete.

`source_document_id` and `source_chunk_id` are the provenance — present when
the task came from a document, null when it did not.

---

## Memory

### `GET /memories` → 200

Everything the long-term store holds for this user, with provenance. A memory
the user cannot see is one they cannot correct.

### `DELETE /memories/{id}` → 204 · `DELETE /memories` → 200

Forget one, or forget everything (returns `{ "deleted": n }`).

---

## What this API deliberately does not offer

| Not here | Why |
| --- | --- |
| `POST /tasks` | Writes go through the validated tool path so the audit log stays complete. |
| A user-id parameter | Ownership comes from the token; see **Conventions**. |
| Streaming chat | Verification can withhold a drafted answer (DECISIONS #89). |
| An endpoint to run a tool directly | The executor enforces the per-agent allowlist; a direct route would bypass it. |
