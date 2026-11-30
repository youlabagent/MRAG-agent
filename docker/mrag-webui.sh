#!/usr/bin/env bash
# Start the MRAG web UI in the container: the settings of host_scripts/start_mrag_webui.sh,
# logging to stdout. HOMER writes scratch files into its working directory, so the web UI (and the
# runs it starts) work from a scratch directory, as on the host.
set -euo pipefail
SCRATCH=/BIO1/MRAG/scratch/webui
mkdir -p "$SCRATCH"
cd "$SCRATCH"
export TMPDIR="$SCRATCH"
export MRAG_BIN="${MRAG_BIN:-/BIO1/MRAG/venvs/paper_qa/bin/mrag}"
export OLLAMA_ENDPOINT="${OLLAMA_ENDPOINT:-http://127.0.0.1:11500}"
export MRAG_MODEL="${MRAG_MODEL:-batiai/qwen3.6-27b:q6}"
exec /BIO1/MRAG/venvs/paper_qa/bin/python /BIO1/MRAG/Agent/orchestrator/webui/app.py
