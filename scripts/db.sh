#!/usr/bin/env bash
# Project-local PostgreSQL, no sudo and no system service.
#
# pgvector is compiled into .pgext/ and reached through PostgreSQL 18's
# extension_control_path, which is why this needs no superuser package
# install. On PostgreSQL 17 or older this approach does not work -- the
# extension would have to be installed system-wide instead.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PGDATA="$ROOT/.pgdata"
PGEXT="$ROOT/.pgext"
PORT="${PGPORT:-5433}"
PGUSER_LOCAL="${PGUSER_LOCAL:-uni}"
export PGHOST=127.0.0.1 PGPORT="$PORT" PGUSER="$PGUSER_LOCAL"

need_pg18() {
  local major
  major="$(pg_config --version | grep -oE '[0-9]+' | head -1)"
  if [ "$major" -lt 18 ]; then
    echo "ERROR: PostgreSQL $major found. This userspace setup needs 18+ for" >&2
    echo "       extension_control_path. Install pgvector system-wide instead." >&2
    exit 1
  fi
}

build_pgvector() {
  [ -f "$PGEXT/lib/vector.so" ] && { echo "pgvector: already built"; return; }
  echo "pgvector: building into $PGEXT"
  mkdir -p "$ROOT/.vendor"
  [ -d "$ROOT/.vendor/pgvector" ] || \
    git clone -q --depth 1 --branch v0.8.1 https://github.com/pgvector/pgvector.git "$ROOT/.vendor/pgvector"
  make -s -C "$ROOT/.vendor/pgvector" PG_CONFIG=$(command -v pg_config)
  make -s -C "$ROOT/.vendor/pgvector" install PG_CONFIG=$(command -v pg_config) \
    datadir="$PGEXT/share" pkglibdir="$PGEXT/lib" bindir="$PGEXT/bin"
}

init_cluster() {
  [ -f "$PGDATA/PG_VERSION" ] && { echo "cluster: already initialised"; return; }
  echo "cluster: initdb -> $PGDATA"
  initdb -D "$PGDATA" -U "$PGUSER_LOCAL" --auth=trust --encoding=UTF8 --locale=C >/dev/null
  cat >> "$PGDATA/postgresql.conf" <<CONF

# ---- project-local, no-sudo configuration ----
port = $PORT
unix_socket_directories = '$PGDATA'
listen_addresses = '127.0.0.1'
extension_control_path = '$PGEXT/share:\$system'
dynamic_library_path = '$PGEXT/lib:\$libdir'
CONF
}

case "${1:-}" in
  setup)
    need_pg18; build_pgvector; init_cluster
    pg_ctl -D "$PGDATA" -l "$PGDATA/server.log" -s start || true
    sleep 1
    for db in uni_dev uni_test; do
      createdb "$db" 2>/dev/null && echo "created $db" || echo "$db exists"
      psql -d "$db" -qtAc "CREATE EXTENSION IF NOT EXISTS vector;" >/dev/null
    done
    echo "pgvector $(psql -d uni_dev -tAc "SELECT extversion FROM pg_extension WHERE extname='vector'")"
    ;;
  start)  pg_ctl -D "$PGDATA" -l "$PGDATA/server.log" -s start && echo "started on :$PORT" ;;
  stop)   pg_ctl -D "$PGDATA" -m fast -s stop && echo "stopped" ;;
  status) pg_isready && psql -d uni_dev -tAc "SELECT 'pgvector '||extversion FROM pg_extension WHERE extname='vector'" ;;
  psql)   shift; psql -d "${1:-uni_dev}" ;;
  reset)
    read -rp "Drop and recreate uni_dev? [y/N] " ok
    [ "$ok" = "y" ] || exit 0
    dropdb --if-exists uni_dev && createdb uni_dev
    psql -d uni_dev -qtAc "CREATE EXTENSION IF NOT EXISTS vector;" >/dev/null
    echo "uni_dev recreated; run 'make migrate'"
    ;;
  *) echo "usage: $0 {setup|start|stop|status|psql|reset}"; exit 1 ;;
esac
