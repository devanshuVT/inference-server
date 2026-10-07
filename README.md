# Inference server: Milestones 1 and 2

Milestone 2 adds continuous batching in `server/scheduler.py` and the HTTP app `server/batched.py`. Milestone 1 remains unchanged in `server/main.py`; `scripts/start-custom.sh` still runs it. Both use the same pinned Qwen2.5-1.5B-Instruct fp16 model. No new Python dependencies are required.

## Start and switch servers

From a fresh bash shell:

```bash
cd ~/inference-server
bash scripts/start-batched.sh
```

The API is still `127.0.0.1:8000`, with the same `POST /generate` and SSE protocol. `/health` adds queue length, active requests, capacity, cache bytes, completed/cancelled counts, and the largest observed decode batch. Before restarting the background Milestone 2 server left by setup:

```bash
cd ~/inference-server
.venv/bin/python scripts/stop-background.py batched
bash scripts/start-batched.sh
```

Stop a foreground server with Ctrl-C. Then start either of these, one at a time:

```bash
# Milestone 1, unchanged single-request server:
bash ~/inference-server/scripts/start-custom.sh

# Milestone 2 vLLM baseline, up to eight active sequences:
bash ~/inference-server/scripts/start-vllm-batched.sh
```

The M1 vLLM launcher `start-vllm.sh` is also preserved and still limits vLLM to one sequence. All launchers share `.server.lock`; starting a second server exits with code 75. Background PIDs for `custom`, `batched`, and `vllm` can be stopped with `scripts/stop-background.py BACKEND`. The current M2 log is `logs/batched-final.log`.

## Scheduler and memory limits

| Environment variable | Default | Accepted range / behavior |
|---|---:|---|
| `MAX_BATCH_SIZE` | 8 | 1–16 fixed KV slots; startup also checks free VRAM |
| `MAX_SEQ_LEN` | 2048 | 64–2048, including chat template and output |
| `MAX_QUEUE_SIZE` | 128 | 1–4096 waiting requests; full queue returns HTTP 429 |
| `DEVICE` | `cuda:0` | CUDA device for the custom servers |
| `VLLM_MAX_BATCH_SIZE` | 8 | Active-sequence limit for the M2 vLLM launcher |

Example: `MAX_BATCH_SIZE=4 MAX_SEQ_LEN=1024 bash scripts/start-batched.sh`.

Requests enter a FIFO queue. A single GPU worker owns the model and KV state. It admits ready requests into free slots between decode steps, prefills each admitted prompt, and performs **one batched model forward for all active decode requests**. While requests are running, admission is limited to one prefill per step so a large queue cannot indefinitely delay existing decodes. Prefill itself is not chunked and briefly delays the next decode step. Completed or cancelled requests free their slots immediately at step boundaries; no entire-batch completion barrier is used. A disconnected stream does not cancel other jobs. Sampling uses each request's temperature.

Each model layer has fp16 K/V arrays shaped `[slots, 2 KV heads, MAX_SEQ_LEN, 128]`. Per-row logical positions determine RoPE and cache writes; attention masks hide unused positions and previous slot occupants. Default cache allocation is **448 MiB**. The loaded model plus cache leaves space for a single long prefill and the desktop. Startup reserves at least 1 GiB of free-memory headroom beyond the cache allocation; configured bounds target this 6 GB card.

Decode always computes eight rows and a fixed 2048-position attention width at the defaults, masking/ignoring empty slots. This costs extra work at low concurrency but keeps compute shapes independent of other active requests and supports exact greedy equality in the test. It does not replay cached answers or run each request's decode separately. Prefill uses math SDPA; decode uses PyTorch's **memory-efficient SDPA** backend, verified on this Turing GPU. Neither backend uses FlashAttention-2 or bf16. The model and KV arrays stay fp16. Fixed-shape decode cannot guarantee identical outputs across different `MAX_BATCH_SIZE`/`MAX_SEQ_LEN` settings, GPU types, or library versions.

## Correctness test

Stop the running server first, then:

```bash
cd ~/inference-server
source scripts/env.sh
flock -n .server.lock env PYTHONPATH=. .venv/bin/python tests/test_batching.py
```

The test compares exact token IDs **and text** for each of eight distinct mixed-length prompts, alone versus all eight submitted together, at temperature zero with up to 48 output tokens. It asserts that the scheduler actually executed a batch of eight. It also checks admission during an existing generation, early completion, cancellation/slot reuse, eight near-limit contexts (2046 input + 2 output tokens), and rejection above the sequence limit. Any mismatch fails the test and is written with the first divergent token and both outputs to `tests/batching_result.json`; results are never normalized or omitted to make equality pass.

## Concurrent benchmarks

Run the custom M2 server, then in another shell:

```bash
cd ~/inference-server
source scripts/env.sh
.venv/bin/python bench/bench.py --backend custom --concurrency 1 4 8 16 \
  --requests 20 --output bench/results_batching.json
```

Stop it, start `bash scripts/start-vllm-batched.sh`, then:

```bash
cd ~/inference-server
source scripts/env.sh
.venv/bin/python bench/bench.py --backend vllm --concurrency 1 4 8 16 \
  --requests 20 --output bench/results_vllm_batching.json
```

Each concurrency level uses 60 measured requests: 20 at each of three prompt lengths, interleaved into a mixed workload. Closed-loop clients immediately issue another request when one finishes. Warmups are excluded. At 16 clients, both servers have an eight-request active capacity and queue excess work. vLLM retains half precision, 80% GPU memory utilization, a 2048-token context, V0/XFormers, eager execution, and no prefix caching. Repetition and sampling parameters are aligned across servers.

**Aggregate throughput = total generated output tokens / elapsed workload wall time.** It is not output tokens divided by the sum of concurrent request latencies. Latency includes server queueing and excludes waiting in the client's executor before dispatch. TTFT measures the first nonempty SSE text. Reports include throughput, p50/p95 latency and TTFT, every raw request, and actual token counts at every concurrency. Per-prompt-group throughput is that group's contribution over the entire level's wall time; group contributions sum to overall throughput. EOS remains enabled, so output lengths may vary. Historical M1 results are preserved in `bench/results.json` and `bench/results_vllm.json`; their sequential metric and prompt scheduling differ from this M2 benchmark.


## Milestone 2 measured results

60 measured requests per concurrency level and backend (480 total), identical 52/172/652-token prompts, maximum 64 output tokens, greedy decoding. All levels on both backends produced 1800 output tokens in total (64/13/13 per prompt group).

| Backend | Clients | Tokens/sec | p50 latency (s) | p95 latency (s) | p50 TTFT (ms) | p95 TTFT (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Custom M2 | 1 | 21.51 | 0.716 | 2.898 | 46.7 | 172.1 |
| Custom M2 | 4 | 67.45 | 0.802 | 3.676 | 211.1 | 266.1 |
| Custom M2 | 8 | 106.92 | 1.017 | 4.461 | 238.0 | 527.9 |
| Custom M2 | 16 | 108.72 | 3.136 | 6.827 | 2010.4 | 2612.3 |
| vLLM | 1 | 66.65 | 0.276 | 0.886 | 40.2 | 114.3 |
| vLLM | 4 | 188.81 | 0.309 | 1.337 | 120.3 | 148.0 |
| vLLM | 8 | 279.24 | 0.421 | 1.814 | 148.6 | 340.7 |
| vLLM | 16 | 274.37 | 1.292 | 2.759 | 893.6 | 1187.2 |

Correctness: **PASS, 0 mismatches across all eight mixed-length prompts**, comparing exact token IDs and text alone versus batched. Admission during an existing decode, cancellation/slot reuse, the full-context boundary, and context rejection also passed. The final boundary test peaked at 3.90 GiB allocated and 4.21 GiB reserved by PyTorch. The scheduler observed eight active requests and admitted new work while other requests were running; the benchmark snapshot is `bench/scheduler_stats.json`.

The original M1 server and launcher files were verified unchanged. M1 was restarted from a clean shell and passed health, normal/SSE parity, input validation, and disconnect-recovery checks. The final state leaves only M2 running; its normal and streaming curl requests passed after a clean-shell restart.

Fixed padded decode work makes the single-client M2 path slower than M1. Batching improves aggregate throughput as concurrency rises, then the eight-slot capacity limits further gains: sixteen clients mostly add queueing latency. vLLM is faster at all tested levels. These are measured results, not a guarantee of universal bitwise determinism or a fixed performance ratio.

## Milestone 1 reference and historical setup

A localhost FastAPI server using Qwen/Qwen2.5-1.5B-Instruct in fp16. It implements prefill and autoregressive decoding directly with `past_key_values`; it never calls `model.generate`. Attention uses PyTorch math SDPA with fp32 intermediate accumulation, fp16 weights and KV cache, and no bf16 or FlashAttention-2. Plain eager attention produced NaNs for this model in fp16; math SDPA fixed the smoke test. One request executes at a time, including streams. Context is limited to 2048 tokens including the chat template and output; output is limited to 512 tokens. `/health` remains responsive during decoding.

### Milestone 1 restart from a fresh bash shell

```bash
cd ~/inference-server
bash scripts/start-custom.sh
```

The restart launchers use the already-downloaded model in offline mode. The server binds only to `127.0.0.1:8000`. `DEVICE=cuda:0` is the default; select another CUDA device by setting `DEVICE`. Do not use multiple uvicorn workers. Stop with Ctrl-C before switching servers. For the custom server left running in the background by setup, first run `.venv/bin/python scripts/stop-background.py custom`. Its log is `logs/custom-final.log`. Both launchers hold the same `flock`, so an attempt to start a second server exits with code 75.

```bash
cd ~/inference-server
bash scripts/start-vllm.sh
```

The vLLM launcher uses the same model on GPU 0, half precision, a 2048-token context, 80% GPU memory utilization, one sequence, eager execution, V0 engine, and XFormers for Turing. It uses a separate `.venv-vllm`. Both servers use port 8000 and must run sequentially. `VLLM_GPU=0` selects the physical GPU for vLLM.

## Requests

In another fresh shell:

```bash
cd ~/inference-server
source scripts/env.sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain radio antennas briefly.","max_tokens":64,"temperature":0}'
curl -fsSN http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Count from one to five.","max_tokens":32,"temperature":0,"stream":true}'
```

Normal responses contain `text`, token counts, finish reason, and timing metrics. Streaming sends `data:` JSON events of type `token` (text delta and token ID), then `done` (the complete response and usage), then `[DONE]`. An SSE error means the request failed; it must not be treated as a complete result. Temperature zero uses greedy decoding; positive temperatures sample from the scaled softmax. Input validation rejects empty prompts, invalid temperatures, and oversized contexts.

For vLLM, use its OpenAI-compatible endpoint:

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-1.5B-Instruct","messages":[{"role":"user","content":"Explain radio antennas briefly."}],"max_tokens":64,"temperature":0}'
```

## Reproduce the benchmarks

Run the custom server first. In another shell:

```bash
cd ~/inference-server
source scripts/env.sh
.venv/bin/python bench/bench.py --backend custom --requests 20 --output bench/results.json
```

Stop the custom server, start vLLM, then:

```bash
cd ~/inference-server
source scripts/env.sh
.venv/bin/python bench/bench.py --backend vllm --requests 20 --output bench/results_vllm.json
```

Each benchmark runs one unmeasured warmup and 20 sequential measured requests at **each** of three prompt lengths: 60 measured requests per backend, temperature zero, maximum 64 output tokens. Both receive identical user messages with their model's chat template. The vLLM requests explicitly disable its model-provided repetition penalty and top-k/top-p filtering to match the custom sampler. JSON includes every sample, actual input/output token counts, and per-length and aggregate statistics. p50/p95 use linear interpolation. Client TTFT measures the first nonempty SSE text, including HTTP and queueing time; tokens/sec is total generated tokens divided by total complete-request wall time, including prefill. This is single-request throughput, not concurrent serving throughput. Model-internal smoke-test timing excludes HTTP and has a different prompt. Desktop GPU load can affect results.

## Isolated installation

No sudo or system package changes are needed. `bin/uv` is a user-local uv 0.8.22 executable; `.python` contains managed Python 3.11.13. `source scripts/env.sh` sets all model, Python package, CUDA and compilation caches inside this project. The local curl executable was extracted from an Ubuntu package into `.tools`, without installing it system-wide.

For this existing checkout, recreate the environments with:

```bash
cd ~/inference-server
source scripts/env.sh
export UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=4
uv venv --python 3.11.13 .venv
.python/cpython-3.11.13-linux-x86_64-gnu/bin/python3.11 scripts/budget.py \
  uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.txt
uv venv --python 3.11.13 .venv-vllm
.venv/bin/python scripts/budget.py \
  uv pip install --python .venv-vllm/bin/python --index-strategy unsafe-best-match -r requirements-vllm.txt
```

Exact resolved dependency snapshots are saved in `requirements.lock.txt` and `requirements-vllm.lock.txt`. Use those instead of the corresponding requirements file to reproduce all transitive versions. Both environments share immutable package files through uv hardlinks, while maintaining separate dependency metadata. This keeps the two CUDA stacks within the 15 GB project budget. Measure total physical usage with `du -sh ~/inference-server` (a single traversal counts hardlinks once). The budget wrapper stops an installation at a conservative 14 GB threshold.

Download/cache and GPU verification:

```bash
cd ~/inference-server
source scripts/env.sh
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count()); assert torch.cuda.is_available()'
.venv/bin/python scripts/budget.py .venv/bin/python -c 'import os; from huggingface_hub import snapshot_download; snapshot_download(os.environ["MODEL_ID"], revision=os.environ["MODEL_REVISION"], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])'
PYTHONPATH=. .venv/bin/python scripts/smoke.py
```

The smoke test prints a completion and tokens/sec, then compares eight cached greedy decoding steps against independent full-prefix forward passes. Run it only when neither server is running. All model downloads are safetensors; remote model code is disabled. The model revision is pinned in `scripts/env.sh` and recorded in `model.json`; set `MODEL_REVISION` when changing models. Model ID overrides must be passed to both the launcher and benchmark (`--model`).

Upstream references: [PyTorch CUDA wheels](https://pytorch.org/get-started/previous-versions/), [vLLM 0.10.2 GPU support](https://docs.vllm.ai/en/v0.10.2/getting_started/installation/gpu.html), [vLLM V0 selection](https://docs.vllm.ai/en/v0.10.2/usage/v1_guide.html).

## Measured results

Ubuntu 26.04.1, one RTX 2060 6 GB, NVIDIA driver 595.91.07, Python 3.11.13, PyTorch 2.8.0+cu128 (bundled CUDA 12.8), vLLM 0.10.2. The desktop continued using roughly 0.5 GB VRAM. The system CUDA toolkit, driver, and system Python were not modified.

| Backend | Output tokens/sec | p50 latency | p95 latency | p50 TTFT | p95 TTFT |
|---|---:|---:|---:|---:|---:|
| Custom | 41.88 | 0.432 s | 1.412 s | 45.1 ms | 168.8 ms |
| vLLM | 68.35 | 0.268 s | 0.858 s | 37.7 ms | 105.3 ms |

Actual chat-formatted prompt lengths were 52, 172, and 652 tokens. Both backends produced 64, 13, and 13 output tokens respectively: EOS was respected, so these are variable-output-length results. See each JSON file for per-length p50/p95 metrics and all 60 samples. The corrected, warmed smoke prompt produced a sensible 23-token answer at 46.27 tokens/sec.

## Validation and resolved setup issues

- CUDA availability and an fp16 GPU matrix multiply passed. Both venvs passed `uv pip check`.
- `curl` returned real completions from both servers; the custom SSE stream also passed.
- Concurrent-client checks confirmed serialized decoding; trying to launch vLLM while the custom server was running exited with lock code 75.
- `scripts/check_server.py` verified normal/SSE output parity, invalid input and context rejection, responsive health during decoding, and recovery after a disconnected stream.
- `scripts/smoke.py` compared the explicit cached decode loop against independent full-prefix forward passes.
- Both launcher scripts were tested with a clean environment containing only HOME, PATH, USER, and LANG. No activated venv or cached shell exports were needed.
- One CUDA wheel download timed out; retrying with a 600-second timeout and four concurrent downloads succeeded.
- Qwen eager fp16 attention produced NaN logits and repeated exclamation marks. Switching to math SDPA fixed this without changing model or KV-cache dtype. Nonfinite logits now raise an explicit error.
- The installation storage monitor initially hit a temporary-file rename race; bounded retries fixed the monitor, and all installed dependencies were verified.
- vLLM offline mode initially used a cache path as its public model name; the launcher now sets `--served-model-name` explicitly.

All these issues were resolved. Both benchmarks completed; vLLM was not skipped. At the end of Milestone 1, only the single-request custom server was left running; the current default running server is Milestone 2. Total allocated project storage, including both venvs, all caches, weights, Python, and tools, was approximately 13.4 GB, below the 15 GB limit.
