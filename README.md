# Milestone 1 LLM inference

A localhost FastAPI server using Qwen/Qwen2.5-1.5B-Instruct in fp16. It implements prefill and autoregressive decoding directly with `past_key_values`; it never calls `model.generate`. Attention uses PyTorch math SDPA with fp32 intermediate accumulation, fp16 weights and KV cache, and no bf16 or FlashAttention-2. Plain eager attention produced NaNs for this model in fp16; math SDPA fixed the smoke test. One request executes at a time, including streams. Context is limited to 2048 tokens including the chat template and output; output is limited to 512 tokens. `/health` remains responsive during decoding.

## Restart from a fresh bash shell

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

All these issues were resolved. Both benchmarks completed; vLLM was not skipped. The final state leaves only the custom server running. Total allocated project storage, including both venvs, all caches, weights, Python, and tools, was approximately 13.4 GB, below the 15 GB limit.
