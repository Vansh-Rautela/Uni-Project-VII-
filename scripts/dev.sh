#!/usr/bin/env bash
# Start the whole stack locally: Postgres (userspace), API, frontend.
# Ctrl-C stops everything it started.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="backend:."
PIDS=()

cleanup() {
  echo
  echo "stopping..."
  for pid in "${PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
  [ "${STARTED_DB:-0}" = "1" ] && ./scripts/db.sh stop
  exit 0
}
trap cleanup INT TERM

if ! PGHOST=127.0.0.1 PGPORT=5433 pg_isready -q 2>/dev/null; then
  ./scripts/db.sh start && STARTED_DB=1 && sleep 1
else
  echo "database: already running on :5433"
fi

uv run alembic upgrade head >/dev/null 2>&1 && echo "migrations: at head"

uv run uvicorn app.main:app --app-dir backend --reload --port 8000 &
PIDS+=($!)

if [ -d frontend/node_modules ]; then
  (cd frontend && pnpm dev) &
  PIDS+=($!)
else
  echo "frontend: skipped (run 'cd frontend && pnpm install' first)"
fi

echo
echo "  API       http://localhost:8000      docs: http://localhost:8000/docs"
echo "  Frontend  http://localhost:5173"
echo "  Ctrl-C to stop"
wait
