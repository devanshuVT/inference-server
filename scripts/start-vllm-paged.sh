#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${VLLM_GPU:-0}"
export VLLM_USE_V1=0
export VLLM_ATTENTION_BACKEND=XFORMERS
exec flock -n -E 75 .server.lock .venv-vllm/bin/vllm serve "$MODEL_ID" \
    --served-model-name "$MODEL_ID" --revision "$MODEL_REVISION" --host 127.0.0.1 --port 8000 --dtype half --gpu-memory-utilization 0.8 \
    --block-size 16 --max-model-len 2048 --max-num-seqs "${VLLM_MAX_BATCH_SIZE:-128}" --max-num-batched-tokens 2048 \
    --enforce-eager --disable-log-requests
