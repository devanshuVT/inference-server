#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
export HF_HUB_OFFLINE=1
export MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-8}"
export MAX_SEQ_LEN="${MAX_SEQ_LEN:-2048}"
exec flock -n -E 75 .server.lock .venv/bin/uvicorn server.batched:app --host 127.0.0.1 --port 8000 --workers 1
