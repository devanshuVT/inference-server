# Inference Server

A small, single-GPU LLM serving project that makes batching, KV-cache allocation, and performance tradeoffs visible in code and measurements. It runs Qwen2.5-1.5B-Instruct in fp16 on a 6 GB RTX 2060 and compares a FastAPI server with vLLM on the same machine.

The custom server has progressed through three preserved implementations: a one-request decode loop, continuous batching with fixed slots, and continuous batching with demand-allocated KV blocks. The current server is the third implementation. Its KV **storage** is paged; its attention path gathers pages into a temporary dense view. It does not implement vLLM's native paged-attention kernel.

## Measured result

In a December 2026 matched localhost HTTP/SSE benchmark, the current server produced **197.25 output tokens/s** at 16 clients, versus **406.32 tokens/s** for vLLM. Those are medians of three repeats of 60 requests each, with 20 requests at each of three prompt lengths (52, 172, and 652 input tokens). All 180 paired requests produced identical output token IDs. Startup and warmup were excluded. These results describe this workload on one RTX 2060, not a general performance ratio.

| Concurrent clients | Custom tokens/s | Custom p95 latency | vLLM tokens/s | vLLM p95 latency |
|---:|---:|---:|---:|---:|
| 1 | 42.89 | 1.402 s | 69.20 | 0.839 s |
| 4 | 120.47 | 2.090 s | 197.05 | 1.278 s |
| 8 | 156.09 | 3.149 s | 294.40 | 1.685 s |
| 16 | 197.25 | 5.135 s | 406.32 | 2.434 s |

The source and raw measurements for this comparison are in [`bench/matched_2026-12-16.py`](bench/matched_2026-12-16.py), [`bench/matched_2026-12-16-summary.json`](bench/matched_2026-12-16-summary.json), and [`bench/matched_2026-12-16-raw.json.gz`](bench/matched_2026-12-16-raw.json.gz). The earlier milestone benchmark files remain in [`bench/`](bench/). Three unique prompts were repeated, so the equality result is deliberately scoped to those prompts.

A short worker trace found that prefill attention and dense KV-head expansion were substantial work in the custom server. An isolated change to the **prefill** attention backend improved custom 16-client throughput to 217.50 tokens/s (+10.3%) without changing the 180 tested outputs. That change is **an experiment, not part of the current server**; the remaining gap has not been assigned to one cause. See [performance notes](docs/PERFORMANCE.md) for method, trace limits, and the next test.

## Run the current server

Tested on Ubuntu 26.04, Python 3.11, PyTorch 2.8.0+cu128, one RTX 2060 (6 GB), and NVIDIA driver 595.99.02. The project pins direct dependencies and the model revision. It requires a working CUDA GPU and does not fall back to CPU. The setup below keeps Python, model weights, and caches under the project directory; it does not modify the system driver or CUDA installation.

```bash
git clone https://github.com/devanshuVT/inference-server.git ~/inference-server
cd ~/inference-server
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
source scripts/env.sh
uv venv --python 3.11 .venv
python3 scripts/budget.py uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.txt
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
python3 scripts/budget.py .venv/bin/python -c 'import os; from huggingface_hub import snapshot_download; snapshot_download(os.environ["MODEL_ID"], revision=os.environ["MODEL_REVISION"], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])'
bash scripts/start-paged.sh
```

The launcher binds to `127.0.0.1:8000`, uses one worker, and holds `.server.lock`. It reads the cached model offline. Stop it with Ctrl-C before starting a different backend. On the original lab PC, the environments and model are already present; from a fresh shell, `cd ~/inference-server && bash scripts/start-paged.sh` is sufficient.

In another shell, try a normal completion and a streaming response:

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain radio antennas briefly.","max_tokens":64,"temperature":0}'
curl -fsSN http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Count from one to five.","max_tokens":32,"temperature":0,"stream":true}'
```

`POST /generate` accepts `prompt`, `max_tokens`, `temperature`, and optional `stream`. A stream sends token events containing text deltas and token IDs, then a completion event and `[DONE]`. `GET /health` reports queue, active batch, block-pool, and memory counters. Generation at temperature zero is greedy.

## Compare with vLLM

Run the two servers **one at a time** on the same GPU. After stopping the custom server, create the separate vLLM environment if needed, then start its existing launcher:

```bash
cd ~/inference-server
source scripts/env.sh
uv venv --python 3.11 .venv-vllm
python3 scripts/budget.py uv pip install --python .venv-vllm/bin/python --index-strategy unsafe-best-match -r requirements-vllm.txt
bash scripts/start-vllm-paged.sh
```

The vLLM launcher uses the same pinned model revision, half precision, 2,048-token context, 16-token blocks, eager execution, and a 128-sequence cap. It exposes `127.0.0.1:8000/v1/chat/completions`. On the original lab PC, `.venv-vllm` is already installed; start it with `bash scripts/start-vllm-paged.sh` after stopping the custom server.

To rerun the matched benchmark from a separate shell, execute each command while its corresponding server is running. Use new output labels to preserve the archived data:

```bash
cd ~/inference-server
source scripts/env.sh
.venv/bin/python bench/matched_2026-12-16.py --backend custom --label rerun-custom --concurrency 16 1 4 8 --repeats 3
# Stop custom, then start vLLM before the next command.
.venv/bin/python bench/matched_2026-12-16.py --backend vllm --label rerun-vllm --concurrency 16 1 4 8 --repeats 3
```

The benchmark records each request, native generated token IDs, prompt token counts, latency, time to first nonempty text token, token arrival times, and whole-device peak VRAM. It measures successful output tokens divided by wall time from the first submission to the final completion. A single-request run takes longer than a 16-client run because every prompt is processed sequentially. The archived raw data is compressed; `gzip -dc bench/matched_2026-12-16-raw.json.gz` prints it.

## How the custom server works

```text
FastAPI /generate → FIFO queue → admission control → running batch
                          │                        │
                          │                 one prefill at a time
                          └→ one decode step advances every active request
                                       │
                         per-request block table → shared fp16 KV block pool
                                       │
                           dense KV gather → PyTorch SDPA → token stream
```

- [`server/main.py`](server/main.py) keeps the original single-request server and explicit `past_key_values` loop.
- [`server/scheduler.py`](server/scheduler.py) and [`server/batched.py`](server/batched.py) keep the fixed-slot batching milestone.
- [`server/paged_scheduler.py`](server/paged_scheduler.py) manages the current queue, active batch, block pool, admission, and youngest-request preemption. It preserves emitted output while moving a preempted request's KV state to CPU RAM.
- [`server/paged.py`](server/paged.py) serves the current FastAPI and SSE endpoints.
- [`tests/test_paged.py`](tests/test_paged.py) checks solo-versus-batched token equality, forced and block-pressure preemption, cancellation, OOM recovery, and block release. Run it only while both servers are stopped:

```bash
cd ~/inference-server
source scripts/env.sh
flock -n .server.lock env PYTHONPATH=. .venv/bin/python tests/test_paged.py
```

The default physical pool contains 1,024 blocks of 16 tokens, occupying 448 MiB of fp16 KV storage for this model. `MAX_BATCH_SIZE` defaults to 128, `MAX_SEQ_LEN` to 2,048, and `MAX_ATTENTION_TOKENS` bounds temporary dense attention workspace. The effective active batch also depends on prompt length and available blocks. No request can exceed the context limit. The project does not use `model.generate`, bf16, FlashAttention-2, distributed GPUs, or a native paged-attention kernel.

The earlier build history, capacity study, failure fixes, and original benchmark commands are preserved in [milestone notes](docs/MILESTONES.md). The pinned model ID and revision are in [`model.json`](model.json) and [`scripts/env.sh`](scripts/env.sh). Model files, caches, environments, and logs are excluded by [`.gitignore`](.gitignore).
