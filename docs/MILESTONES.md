# Inference server — Milestone 3

M3 fixes the single-client regression and adds paged KV management in `server/paged_scheduler.py`, with the API in `server/paged.py`. M1 (`server/main.py`) and M2 (`server/scheduler.py`, `server/batched.py`) and their launchers remain available unchanged. The model is still the pinned Qwen2.5-1.5B-Instruct, fp16, on the RTX 2060. No driver, system CUDA, system Python, or dependency changes were needed.

## Start from a fresh shell

```bash
cd ~/inference-server
# Stop the M3 background process left by setup before restarting it:
.venv/bin/python scripts/stop-background.py paged
bash scripts/start-paged.sh
```

For subsequent foreground runs, stop with Ctrl-C. Run only one server at a time; all launchers share `.server.lock`. M3 listens only on `127.0.0.1:8000`; its API and SSE format are unchanged. `/health` reports free/used/peak KV blocks, preemptions, active batch size and PyTorch peak memory. The final log is `logs/paged-final.log`.

```bash
# After stopping M3, run the current vLLM baseline:
bash ~/inference-server/scripts/start-vllm-paged.sh
# Or restore either earlier milestone:
bash ~/inference-server/scripts/start-custom.sh
bash ~/inference-server/scripts/start-batched.sh
```

These are alternatives, not commands to run together. The M3 vLLM launcher uses 128 maximum sequences, block size 16, half precision, 2048 context, GPU memory utilization 0.8, eager execution, V0 and XFormers. Previous vLLM launchers remain unchanged.

## Regression diagnosis and fix

The dominant regression was attention over the entire 2048-position padded slot width. A controlled same-model decode ablation measured **41.96 ms/step** with M2's full padding, **21.40 ms** with the live context width, and **21.33 ms** with both live width and active rows. These comparisons keep the Python decode loop and its token readback the same. Empty-row compute and scheduler overhead were not the dominant cause. The profiler's corrected-shape trace is in `bench/profile_active.txt`; synchronized wall timings and repetitions are in `bench/profile_decode.json`.

M3 decodes only active rows, attends over the longest live context in that batch with per-row masks, and uses a zero-copy contiguous-page view for a single request when possible. Multi-request/fragmented caches are gathered into temporary active-length tensors. The finite-logit check and greedy token selection now share one device-to-host synchronization. Model forwards still use an explicit decode loop, never `model.generate`.

Run the profiling ablation with every server stopped:

```bash
cd ~/inference-server
source scripts/env.sh
flock -n .server.lock env PYTHONPATH=. .venv/bin/python scripts/profile_decode.py
```

The M1 microprofile is a different timing path from the historical HTTP benchmark. The performance gate uses the requested **41.88 tok/s historical HTTP reference** and requires at least **37.692 tok/s**; the measured M3 HTTP result is recorded below.

## Pages, admission, and preemption

| Setting | Default | Meaning |
|---|---:|---|
| `MAX_BATCH_SIZE` | 128 | Configured active-request cap, 1–256; actual admission also depends on memory |
| `MAX_SEQ_LEN` | 2048 | Maximum prompt plus output, 64–2048 |
| `KV_NUM_BLOCKS` | 1024 | Physical pool capacity; startup requires 1 GiB free headroom after allocation |
| `KV_RESERVE_TOKENS` | 32 | Admission reserve, capped by remaining requested output |
| `MAX_ATTENTION_TOKENS` | 32768 | Bound on batch size × longest possible request context, protecting temporary SDPA workspace |
| `MAX_QUEUE_SIZE` | 128 | Maximum waiting requests; excess returns HTTP 429 |
| `VLLM_MAX_BATCH_SIZE` | 128 | M3 baseline sequence cap |

**Block size is 16 tokens.** Each request owns a logical-to-physical block table. A free-block deque and ownership map allocate pages as needed. The 1024-page physical fp16 buffer is preallocated once (448 MiB); requests do not reserve fixed 2048-token slots. Released pages return to the shared pool, rather than triggering CUDA allocation/free calls. Peak CUDA memory therefore need not drop after a request completes even though every block is available again.

Admission requires blocks for the prompt plus the reserve, and sufficient temporary attention-workspace budget. A request that cannot fit even by itself is rejected. As decoding crosses a 16-token boundary, the scheduler allocates another block. If free blocks are insufficient, it preempts the **youngest originally submitted active request**, copies its exact fp16 KV values to CPU RAM, releases all of its GPU blocks, and requeues it. Its output tokens and stream state are retained. Resumption allocates fresh blocks and restores the KV values; it does not recompute or re-emit the prefix. Swapped requests wait for a completion/cancellation (or an otherwise empty batch), avoiding immediate swap thrashing. CPU snapshots are released on resume or cancellation.

CUDA decode-workspace OOMs also preempt the youngest request and retry, at most three times. A failed partial forward has not advanced logical lengths, so its current-token writes are overwritten on retry. Persistent failures become explicit errors with block cleanup. Model and cache stay fp16; prefill uses math SDPA and decode uses Turing-compatible memory-efficient SDPA, with no bf16 or FlashAttention-2.

This implements **paged persistent KV storage**, not a custom fused CUDA paged-attention kernel. Attention still gathers a compact temporary view padded to the longest active context. The workspace admission guard is important for mixes of very short and near-2048-token requests.

## Tests and capacity reproduction

With all servers stopped:

```bash
cd ~/inference-server
source scripts/env.sh
flock -n .server.lock env PYTHONPATH=. .venv/bin/python tests/test_paged.py
flock -n .server.lock env PYTHONPATH=. .venv/bin/python scripts/capacity_paged.py
```

`tests/paged_result.json` records exact solo-versus-eight token IDs/text, forced-preemption equality, actual block-pressure youngest-first preemption, cancellation including swapped requests, an injected CUDA OOM, the workspace bound, and block ownership/free-pool checks. It checks that all 1024 blocks return on completion and shutdown. No output normalization or cached-answer substitution is used.

The first pressure fixture ended at EOS after 13 tokens, so it did not exhaust the pool. That failed fixture result is retained in `tests/paged_attempt1.json`; the corrected fixture explicitly asserts 64 generated tokens. Final tests use the corrected workload, and any mismatch still fails and is recorded.

Capacity is workload-dependent. The sweep uses 52-token chat-formatted prompts and 64 generated tokens. **128 is the largest full batch tested without preemption**; each request needs eight blocks by the end, filling all 1024 blocks. All 256 requested jobs also completed, with a peak of 170 active requests and 42 preemptions. The sweep raises its waiting queue to 512; the server default remains 128. Longer prompts have a smaller effective active limit. See `bench/capacity_paged.json` for every measured run and peak memory.

## Concurrency benchmarks and peak VRAM

Start M3; in another shell:

```bash
cd ~/inference-server
source scripts/env.sh
.venv/bin/python bench/bench.py --backend custom --concurrency 1 4 8 16 \
  --requests 20 --record-vram --output bench/results_paged.json
```

Stop M3, start `scripts/start-vllm-paged.sh`, then:

```bash
cd ~/inference-server
source scripts/env.sh
.venv/bin/python bench/bench.py --backend vllm --concurrency 1 4 8 16 \
  --requests 20 --record-vram --output bench/results_vllm_paged.json
```

Each level/backend has 60 measured requests, 20 each at 52/172/652 input tokens, mixed in round-robin order. Maximum output is 64 tokens, temperature zero, EOS enabled, same chat template and sampler parameters. Throughput is **total output tokens / workload wall time**, including prefill and queueing, not divided by summed concurrent request latency. Raw samples, p50/p95 latency and first-nonempty-SSE-text TTFT are saved.

`--record-vram` samples NVML used memory every 20 ms from warmup through completion. It includes the desktop and CUDA contexts, and is a sampled lower bound rather than an allocator high-water mark. M3 `/health` also reports PyTorch allocated/reserved high-water marks. Prior M2 results did not sample per-level NVML memory, so no such historical peak is invented. Both current servers have a 128-request cap; M2's historical cap was eight.

## M3 measured results

| Clients | M2 tok/s | M2 p95 (s) | M3 tok/s | M3 p95 (s) | vLLM tok/s | vLLM p95 (s) | M3 peak VRAM (GiB) | vLLM peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 21.51 | 2.898 | 43.14 | 1.378 | 68.34 | 0.857 | 4.716 | 5.081 |
| 4 | 67.45 | 3.676 | 117.23 | 2.146 | 192.22 | 1.308 | 4.716 | 5.735 |
| 8 | 106.92 | 4.461 | 151.72 | 3.249 | 286.31 | 1.753 | 4.716 | 5.829 |
| 16 | 108.72 | 6.827 | 176.76 | 5.772 | 365.01 | 2.741 | 4.778 | 5.960 |

**Regression gate: PASS.** C1 is 43.14 tok/s, 3.00% above the M1 41.88 tok/s reference. M2 is the preserved historical run; M3 and vLLM were freshly benchmarked sequentially with 128-request caps. Each level produced 1800 output tokens over 60 measured requests.

| Backend | Clients | p50 latency (s) | p50 TTFT (ms) | p95 TTFT (ms) |
|---|---:|---:|---:|---:|
| M3 | 1 | 0.412 | 45.5 | 165.4 |
| M3 | 4 | 0.497 | 180.0 | 230.4 |
| M3 | 8 | 0.784 | 193.6 | 488.8 |
| M3 | 16 | 1.734 | 259.3 | 1021.3 |
| vLLM | 1 | 0.266 | 39.0 | 105.8 |
| vLLM | 4 | 0.306 | 117.4 | 141.9 |
| vLLM | 8 | 0.417 | 144.3 | 302.3 |
| vLLM | 16 | 0.742 | 372.4 | 554.5 |

**Tests: PASS.** Zero solo/batch mismatches across eight mixed prompts. Forced preemption and real block-pressure preemption reproduced the 64-token baseline exactly; the youngest request was preempted and the oldest was protected. Injected decode OOM recovered with identical output. Active, queued and swapped cancellation freed all blocks. All 1024 blocks were free after tests, after shutdown and after the HTTP benchmark.

The 128-active capacity run peaked at 5.088 GiB NVML used memory; the 256-job pressure run peaked at 5.186 GiB. These sampled values include the desktop. They are workload-specific, not a promise that 128 maximum-length contexts fit.

The final state leaves only M3 on localhost. Normal/SSE parity, input validation, health responsiveness and disconnect recovery passed. M1/M2 implementation and launcher files are unchanged. Project storage remains below 15 GB.

## Historical Milestone 2 and Milestone 1 reference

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

All these issues were resolved. Both benchmarks completed; vLLM was not skipped. At the end of Milestone 1, only the single-request custom server was left running; the default at the end of Milestone 2 was its batching server. Total allocated project storage, including both venvs, all caches, weights, Python, and tools, was approximately 13.4 GB, below the 15 GB limit.
