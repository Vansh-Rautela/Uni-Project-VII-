# Operations

Running, inspecting and repairing a local instance. The single most common
failure is the first entry under [Troubleshooting](#troubleshooting): the
database is a userspace cluster and does **not** survive a reboot.

---

## Starting up

```bash
make up
```

That starts the userspace PostgreSQL if it is not already running, applies
migrations to head, then runs the API on `:8000` and the frontend on `:5173`.
Ctrl-C stops everything it started — including the database, but only if it
was the one that started it.

The pieces separately, when one of them is misbehaving:

```bash
make db-start     # userspace Postgres on :5433
make api          # uvicorn with reload, :8000
make frontend     # vite, :5173
make worker       # reminder scheduler (optional; nothing else depends on it)
```

### Health check

```bash
make db-status                       # up/down, and which pgvector version
curl -s localhost:8000/health
curl -s localhost:8000/openapi.json  # the authoritative endpoint list
```

`/health` reports a per-component status rather than a single flag, because the
API starts perfectly well with no database behind it and then fails on the
first real request. Each component carries the detail you would otherwise go
digging for:

```json
{"status": "ok", "version": "0.1.0", "components": {
  "database": {"status": "ok", "info": {"pgvector": "0.8.1",
               "migration": "d2ee58bd5897", "chunks_embedding_dim": 384}},
  "embedder": {"status": "ok", "info": {"name": "sentence-transformers:BAAI/bge-small-en-v1.5", "dim": 384}},
  "llm":      {"status": "ok", "info": {"routes": {"supervisor": "ollama:qwen2.5:7b-instruct", "...": "..."}}}}}
```

`chunks_embedding_dim` against the embedder's `dim` is the check worth reading
first: a mismatch there means retrieval is broken in a way nothing else
reports.

---

## The database

This project runs **its own PostgreSQL 18 cluster in userspace**, on port
5433, under `.pgdata/`. No system service, no `sudo`, nothing installed
outside the repository. pgvector 0.8.1 is compiled into `.pgext/` and reached
through PostgreSQL 18's `extension_control_path`.

That design choice is the reason for the most common operational surprise:
nothing restarts this cluster for you. `systemctl` does not know about it.
After a reboot, `make db-start`.

PostgreSQL 17 or older cannot do this — `extension_control_path` is new in
18 — and `scripts/db.sh` refuses to continue rather than half-work.

| Command | Effect |
| --- | --- |
| `make db-setup` | Build pgvector, `initdb`, create `uni_dev` and `uni_test`, enable the extension. Idempotent. |
| `make db-start` / `db-stop` | `pg_ctl` on `.pgdata/`. |
| `make db-status` | Readiness plus the installed pgvector version. |
| `make db-reset` | **Destructive.** Drops and recreates `uni_dev`. Prompts first. |
| `make migrate` | `alembic upgrade head`. |

Direct access:

```bash
PGHOST=127.0.0.1 PGPORT=5433 psql -U uni -d uni_dev
```

Server log: `.pgdata/server.log`. It is the first place to look when
`db-start` reports success and connections still fail.

---

## Configuration

`.env`, copied from `.env.example`, which documents every key inline. The
ones that matter operationally:

| Key | Note |
| --- | --- |
| `DATABASE_URL` | `postgresql+psycopg://uni@127.0.0.1:5433/uni_dev` |
| `JWT_SECRET` | Unset means a random key per process, so **every restart invalidates every token**. Set it if you are tired of signing in. |
| `LLM_DEFAULT` | `provider:model`. Default `ollama:qwen2.5:7b-instruct` — local, free, no key. |
| `LLM_<AGENT>` | Per-agent override. `LLM_SUPERVISOR=anthropic:claude-opus-5` is the one worth trying first; routing is where a weak model hurts most. |
| `EMBEDDER` / `EMBEDDING_DIM` | Must stay 384-d to match `chunks.embedding`. Changing it is a migration plus a full re-ingest, not a runtime flag. |
| `ABLATION__*` | The defaults **are** the full system. Only the evaluation harness should set these. |

Which models a configured provider actually offers:

```bash
make llm-models
```

### Running with no model service at all

```bash
LLM_DEFAULT=fake EMBEDDER=hashing:384 make api
```

`FakeLLM` returns scripted structured output and `hashing:384` is a
deterministic non-semantic embedder. This is what CI uses. It exercises every
path except model quality, and retrieval results under it are meaningless by
construction.

---

## Evaluation

```bash
make eval           # the scenario suite -> eval/results/latest.*
make eval-live      # the same suite against the configured live model -> live.*
make eval-report    # assemble docs/EVAL_REPORT.md from eval/results/
make eval-all       # reproduce every number in the report (slow; retrains)
```

`make eval` scripts the model, so its latency is the **system's own
overhead** — and its stage table says where that overhead goes. `make
eval-live` runs the identical suite against the configured provider with
nothing scripted, and writes to `live.*` so it can never overwrite the file
that gates a commit. The difference between the two latency columns is
inference.

A live run measures the model as well as the system, so a scenario failing
under it is a finding to read, not a broken build — it exits 0 either way.

`eval/results/*.json` is **committed**. `make eval-report` only reads those
files, so the report can be regenerated without a model service. `make
eval-all` is the slow path: it retrains the NLP models and re-runs the
baselines, and it will overwrite committed results.

Each harness separately, when you only need one number:

```bash
make retrieval-eval    # Precision@K, Recall@K, unsupported-answer rate
make memory-eval       # memory write precision and recall
make verify-eval       # failure-detection rate of the verification stage
make ablations         # the scenario suite under all seven ablations
make nlp-baselines     # rule, TF-IDF and LLM few-shot intent baselines
make calibrate         # where the sufficiency threshold should sit
```

Every run records its git SHA, seed and config snapshot. A result whose SHA
does not match the tree it is quoted against is a stale result.

---

## Troubleshooting

**Tests that passed this morning now skip in bulk.**
The database stopped — almost certainly a reboot. `make db-start`. Expect
362 passed / 1 skipped; a run that skips roughly 80 is the `needs_db` tests
opting out. Check this *before* a demo, not during one.

**`db-start` succeeds, connections refuse.**
Read `.pgdata/server.log`. Usual causes: port 5433 taken by an earlier
cluster that was not stopped cleanly, or a stale `postmaster.pid`.

**`CREATE EXTENSION vector` fails.**
`.pgext/lib/vector.so` is missing or was built against a different PostgreSQL.
`rm -rf .pgext .vendor/pgvector && make db-setup`.

**Every request 401s after a restart.**
`JWT_SECRET` is unset, so the process generated a new one and all existing
tokens are now signed with a dead key. Sign in again, or set it.

**Chat answers arrive but take 10+ seconds.**
Normal for the local 7B model: routing alone is 3.6–6.3 s of a typical ~11 s
request. Point `LLM_SUPERVISOR` at a hosted model to see where the time
actually goes, and read the trace — it timestamps every stage.

**A trace shows "empty plan replaced from the intent map".**
The local Supervisor returned an empty plan. The guard caught it and routed
from the deterministic intent map instead, which is why the request still
succeeded. Intermittent with `qwen2.5:7b`; the trace records it rather than
hiding it (DECISIONS #88).

**Ollama is not responding.**
`curl -s localhost:11434/api/tags`. If it is down the whole chat path fails
with a provider error; nothing falls back to a weaker model silently, by
design.

**Uploads fail with 415.**
Suffix not on the allowlist. Nothing recovers from this by guessing content
type.

**The frontend loads but every call fails.**
Vite proxies to `:8000`. Check the API is actually up — `make frontend`
starts happily without it.

---

## Inspecting what happened

Every request leaves three records, and they are the right tool before
reaching for the logs:

- **The trace** — `GET /traces/{request_id}`, or "Inspect trace" in the
  console. Per-stage timings, the routing plan with its reason, retrieval
  scores, every tool proposal with its validation outcome, and the
  verification report.
- **`tool_audit_log`** — every proposal, *including the rejected ones*, with
  proposed arguments, validation outcome, executed arguments and result.
- **`eval_runs`** — one row per harness run with its metrics, git SHA and seed.

```sql
-- what was proposed and what was refused, most recent first
SELECT created_at, agent, tool_name, validation_ok, error
FROM tool_audit_log ORDER BY created_at DESC LIMIT 20;
```

Logs are structured; `LOG_JSON=true` makes them machine-readable, and the
local default of `false` makes them readable by a person.

---

## Resetting

| Goal | Command |
| --- | --- |
| Clear caches | `make clean` (keeps the database and trained artifacts) |
| Fresh database, same schema | `make db-reset && make migrate` |
| Fresh everything | `make db-reset && make migrate && make setup` |
| Retrained models | `make train-nlp` (slow; writes `nlp/artifacts/`) |

`make clean` deliberately leaves `.pgdata/` and the trained model artifacts
alone. Both are expensive to rebuild and neither is a cache.
