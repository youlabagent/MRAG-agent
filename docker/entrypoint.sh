#!/usr/bin/env bash
# MRAG container entrypoint (runs under tini in Docker).
#
# The code reaches its two LLM servers at fixed local ports, as on the original host:
#   127.0.0.1:11500  report text (run.toml [llm].endpoint default, web UI detect)
#   127.0.0.1:11501  target scoring, evidence audit, enrichment judgement, web UI chat
# With docker compose the Ollama servers are separate containers. When MRAG_REPORT_LLM and/or
# MRAG_SCORER_LLM are set (host:port), the two local ports are forwarded to them, so every
# built-in default keeps working without editing run.toml. A port that is already listening (for
# example an Ollama server on the same node under Apptainer) is left alone.
set -euo pipefail

listening() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }

forward() {
    local port="$1" target="$2" pid
    [ -n "$target" ] || return 0
    if listening "$port"; then
        echo "[mrag] 127.0.0.1:${port} is already in use; not forwarding it to ${target}" >&2
        return 0
    fi
    socat "TCP-LISTEN:${port},bind=127.0.0.1,reuseaddr,fork" "TCP:${target}" >/dev/null 2>&1 &
    pid=$!
    sleep 0.2
    kill -0 "$pid" 2>/dev/null || { echo "[mrag] could not forward 127.0.0.1:${port} to ${target}" >&2; exit 1; }
}
forward 11500 "${MRAG_REPORT_LLM:-}"
forward 11501 "${MRAG_SCORER_LLM:-}"

# Compose can run the container as any uid (MRAG_UID), and that uid may have no passwd entry.
# Python's getpass.getuser() (used by torch) then fails unless USER or LOGNAME is set.
export USER="${USER:-$(id -un 2>/dev/null || echo mrag)}"
export LOGNAME="${LOGNAME:-$USER}"

# Temporary files go to the (mounted) scratch directory, as on the host; fall back to /tmp.
if ! mkdir -p "${TMPDIR:-/tmp}" 2>/dev/null || [ ! -w "${TMPDIR:-/tmp}" ]; then
    export TMPDIR=/tmp
fi

if [ -z "$(ls -A /data/reference 2>/dev/null || true)" ]; then
    echo "[mrag] note: nothing is mounted at /data/reference; analysis steps need the reference" \
         "data (see DOCKER.md). Run 'mrag-doctor' to check the setup." >&2
fi

exec "$@"
