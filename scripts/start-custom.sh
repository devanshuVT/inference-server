#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
export HF_HUB_OFFLINE=1
# Shared process lock prevents the two launchers from using the GPU together.
exec flock -n -E 75 .server.lock .venv/bin/uvicorn server.main:app --host 127.0.0.1 --port 8000 --workers 1
