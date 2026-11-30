#!/usr/bin/env bash
# MRAG container entrypoint (runs under tini).
#
# The code reaches its two LLM servers at fixed local ports, as on the original host:
#   127.0.0.1:11500  report text (run.toml [llm].endpoint default, web UI detect)
#   127.0.0.1:11501  target scoring, evidence audit, enrichment judgement, web UI chat
# With docker compose the Ollama servers are separate containers. When MRAG_REPORT_LLM and/or
# MRAG_SCORER_LLM are set (host:port), the two local ports are forwarded to them, so every
# built-in default keeps working without editing run.toml.
set -euo pipefail

forward() {
    local port="$1" target="$2"
    [ -n "$target" ] || return 0
    socat "TCP-LISTEN:${port},bind=127.0.0.1,reuseaddr,fork" "TCP:${target}" >/dev/null 2>&1 &
}
forward 11500 "${MRAG_REPORT_LLM:-}"
forward 11501 "${MRAG_SCORER_LLM:-}"

if [ -z "$(ls -A /data/reference 2>/dev/null || true)" ]; then
    echo "[mrag] note: nothing is mounted at /data/reference; analysis steps need the reference" \
         "data (see DOCKER.md). Run 'mrag-doctor' to check the setup." >&2
fi

exec "$@"
