# Grounded

Grounded is a B.Tech minor-project prototype for document-grounded conversational assistance. It accepts user documents, answers questions with evidence, and creates source-linked tasks and reminders.

## Features

- Ingest PDF, DOCX, TXT, and Markdown files.
- Retrieve passages with page-level provenance.
- Refuse answers when the supplied documents do not support them.
- Extract intent and entities, then request clarification for incomplete actions.
- Validate tool calls, record an audit trail, and verify database writes.

## Technology

Python, FastAPI, LangGraph, PostgreSQL with pgvector, React, TypeScript, DistilBERT, BGE embeddings, and Ollama.

## Run locally

Install PostgreSQL 18+, `uv`, `pnpm`, and a C compiler. Ollama is optional for live local-model evaluation.

```bash
make setup
cd frontend && pnpm install && cd ..
make up
```

Open <http://localhost:5173>. API documentation is at <http://localhost:8000/docs>.

## Checks

```bash
make test       # unit and integration tests
make eval       # deterministic end-to-end checks
make eval-live  # checks with the configured local model
make eval-all   # reproduce the reported evaluation results
```

See [docs/EVAL_REPORT.md](docs/EVAL_REPORT.md) for results and limitations. Additional design and operating notes are in [docs](docs/).

## Deliverables

- [Final report PDF](deliverables/Minor_Project_Final_Report.pdf)
- [Final report DOCX](deliverables/Minor_Project_Final_Report.docx)
- [Final presentation](deliverables/Minor_Project_Final_Presentation.pptx)

## Scope

This academic prototype works only with user-provided documents and a constrained tool set. It is not intended for unrestricted web access, arbitrary code execution, or high-stakes autonomous decisions.
