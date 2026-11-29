# One command to start the system, one command to run the evaluation (Section 16).
.DEFAULT_GOAL := help
SHELL := /bin/bash
export PYTHONPATH := backend:.

.PHONY: help setup up down api worker frontend db-setup db-start db-stop db-status db-reset \
        migrate migration test test-all lint format typecheck check eval eval-all eval-live eval-report ablations retrieval-eval memory-eval verify-eval calibrate nlp-data nlp-stats nlp-check nlp-baselines nlp-layer nlp-variance train-nlp llm-models clean

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

# ---------------------------------------------------------------- setup ----
setup: ## First-time setup: deps, local Postgres + pgvector, migrations
	uv sync --extra ml --group dev
	./scripts/db.sh setup
	$(MAKE) migrate
	@test -f .env || (cp .env.example .env && echo "created .env from .env.example")
	@echo "Setup complete. 'make up' starts everything."

# ------------------------------------------------------------------ run ----
up: ## Start database, API and frontend together (Ctrl-C stops all)
	./scripts/dev.sh

down: db-stop ## Stop the database (API/frontend stop with Ctrl-C)

api: ## API only, with reload
	uv run uvicorn app.main:app --app-dir backend --reload --port 8000

worker: ## Reminder scheduler only
	uv run python -m worker.main

frontend: ## Frontend dev server only
	cd frontend && pnpm dev

# ------------------------------------------------------------ database ----
db-setup: ## Build pgvector and initialise the userspace cluster
	./scripts/db.sh setup
db-start: ## Start the userspace Postgres
	./scripts/db.sh start
db-stop: ## Stop the userspace Postgres
	./scripts/db.sh stop
db-status: ## Is the database up, and which pgvector version
	./scripts/db.sh status
db-reset: ## Drop and recreate uni_dev (destructive, prompts first)
	./scripts/db.sh reset

migrate: ## Apply migrations to head
	uv run alembic upgrade head
migration: ## Autogenerate a migration: make migration m="what changed"
	uv run alembic revision --autogenerate -m "$(m)"

# ----------------------------------------------------------- quality ----
test: ## Unit and integration tests (no API key, no network)
	uv run pytest -q
test-all: ## Also run the live-LLM smoke tests (needs credentials)
	uv run pytest -q -m "live_llm or not live_llm"
lint: ## Lint
	uv run ruff check backend eval nlp worker
format: ## Format
	uv run ruff format backend eval nlp worker
typecheck: ## Type check
	uv run mypy
check: lint typecheck test ## Everything CI runs

# -------------------------------------------------------------- project ----
eval: ## Run the full evaluation harness and write eval/results/
	uv run python -m eval.runner --all
memory-eval: ## Memory write precision and recall on the labelled turn set
	uv run python -m eval.memory_eval
ablations: ## Run the scenario suite under every ablation (Section 12)
	uv run python -m eval.ablation_study
eval-live: ## Run the scenario suite against the configured live model (slow, not a gate)
	uv run python -m eval.runner --all --live
eval-report: ## Assemble docs/EVAL_REPORT.md from eval/results/
	uv run python -m eval.report_card
eval-all: ## Reproduce every number in docs/EVAL_REPORT.md (slow: retrains the NLP models)
	$(MAKE) nlp-baselines
	$(MAKE) train-nlp
	$(MAKE) nlp-variance
	$(MAKE) nlp-layer
	$(MAKE) eval
	$(MAKE) retrieval-eval
	$(MAKE) memory-eval
	$(MAKE) verify-eval
	$(MAKE) ablations
	$(MAKE) eval-report
	@echo "docs/EVAL_REPORT.md is up to date."
verify-eval: ## Failure-detection rate of the verification stage
	uv run python -m eval.verification_eval --strict
retrieval-eval: ## Precision@K, Recall@K and the unsupported-answer rate
	uv run python -m eval.retrieval_eval
calibrate: ## Measure where the evidence-sufficiency threshold should sit
	uv run python -m eval.calibrate
nlp-data: ## Regenerate the NLP dataset and lock the frozen test split
	uv run python -m nlp.data.generate
	uv run python -m nlp.data.dialogues
	uv run python -m nlp.data.stats --lock
nlp-stats: ## Print every dataset statistic quoted in the dataset card
	uv run python -m nlp.data.stats
nlp-check: ## Fail if the frozen test split has changed
	uv run python -m nlp.data.stats --check
nlp-baselines: ## Run the rule, TF-IDF and LLM baselines and write results
	uv run python -m nlp.baselines.run_all
nlp-variance: ## Measure how much the comparison depends on the data seed
	uv run python -m nlp.variance
nlp-layer: ## Evaluate references, temporal normalisation and ambiguity
	uv run python -m nlp.evaluate_layer
train-nlp: ## Train the intent classifier and entity tagger, write the comparison
	uv run python -m nlp.train.run_all
llm-models: ## List the models each configured provider actually offers
	uv run python -m scripts.list_models

clean: ## Remove caches (keeps the database and trained artifacts)
	find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache .mypy_cache
