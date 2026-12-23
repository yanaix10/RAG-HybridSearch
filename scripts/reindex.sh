#!/usr/bin/env bash
set -euo pipefail

# One-command re-index script (works locally with .venv or inside Docker container).
if command -v rag-cli >/dev/null 2>&1; then
    exec rag-cli reindex "$@"
elif [ -x ".venv/bin/rag-cli" ]; then
    exec .venv/bin/rag-cli reindex "$@"
else
    exec python -m rag_hybrid.cli reindex "$@"
fi
