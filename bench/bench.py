#!/usr/bin/env python3
"""Closed-loop concurrent SSE benchmark with identical workloads on both backends."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import time
import urllib.request


def percentile(values, q):
    values = sorted(values)
    index = (len(values) - 1) * q
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def request(base, backend, model, prompt, max_tokens):
    payload = {"max_tokens": max_tokens, "temperature": 0.0, "stream": True}
    if backend == "custom":
        payload["prompt"] = prompt
        route = "/generate"
    else:
        payload.update(model=model, messages=[{"role": "user", "content": prompt}],
                       stream_options={"include_usage": True},
                       repetition_penalty=1.0, top_p=1.0, top_k=-1)
        route = "/v1/chat/completions"
    req = urllib.request.Request(base + route, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    first, usage, done = None, None, False
    with urllib.request.urlopen(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("type") == "error" or "error" in event:
                raise RuntimeError(event)
            if backend == "custom":
                text = event.get("text", "") if event.get("type") == "token" else ""
            else:
                choices = event.get("choices", [])
                text = choices[0].get("delta", {}).get("content", "") if choices else ""
            if text and first is None:
                first = time.perf_counter() - started
            if event.get("usage"):
                usage = event["usage"]
    elapsed = time.perf_counter() - started
    if not done or usage is None or first is None:
        raise RuntimeError("Incomplete stream, missing usage, or no generated text")
    count = usage["completion_tokens"]
    return {"latency_s": elapsed, "ttft_s": first, "completion_tokens": count,
            "prompt_tokens": usage["prompt_tokens"], "tokens_per_second": count / elapsed}


def summary(rows, wall_time_s):
    return {"requests": len(rows),
            "latency_p50_s": percentile([r["latency_s"] for r in rows], .5),
            "latency_p95_s": percentile([r["latency_s"] for r in rows], .95),
            "ttft_p50_s": percentile([r["ttft_s"] for r in rows], .5),
            "ttft_p95_s": percentile([r["ttft_s"] for r in rows], .95),
            "tokens_per_second": sum(r["completion_tokens"] for r in rows) / wall_time_s,
            "wall_time_s": wall_time_s,
            "total_output_tokens": sum(r["completion_tokens"] for r in rows),
            "mean_prompt_tokens": statistics.mean(r["prompt_tokens"] for r in rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["custom", "vllm"], default="custom")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--requests", type=int, default=20, help="Requests PER prompt length at EACH concurrency")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--concurrency", type=int, nargs="+", choices=[1, 4, 8, 16], default=[1])
    parser.add_argument("--output", default="bench/results.json")
    parser.add_argument("--record-vram", action="store_true", help="Sample whole-GPU memory via NVML every 20 ms")
    args = parser.parse_args()
    if args.requests < 1:
        parser.error("--requests must be positive")
    workloads = []
    for label, repetitions in [("short", 0), ("medium", 12), ("long", 60)]:
        prompt = ("Context: Radio signals carry information over the air. " * repetitions
                  + "Write a numbered list of 100 useful facts about radio communication. Keep going until the list is complete.")
        workloads.append((label, prompt))
    result = {"status": "running", "backend": args.backend, "model": args.model,
              "timestamp": datetime.now(timezone.utc).isoformat(), "max_tokens": args.max_tokens,
              "temperature": 0, "concurrency_levels": args.concurrency,
              "requests_per_length": args.requests,
              "method": "Closed-loop clients; 3 mixed prompt lengths interleaved. Throughput=total output tokens / elapsed workload wall time. TTFT=first nonempty SSE text. Latency includes server queueing, excludes client executor wait. Warmups excluded.",
              "runs": []}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        for concurrency in args.concurrency:
            monitor = None
            if args.record_vram:
                from vram import VRAMMonitor
                monitor = VRAMMonitor().start()
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                warm = [pool.submit(request, args.url, args.backend, args.model,
                                    workloads[i % 3][1], args.max_tokens) for i in range(max(3, concurrency))]
                for future in warm:
                    future.result()
                def measured(index, label, prompt, started):
                    dispatched = time.perf_counter() - started
                    row = request(args.url, args.backend, args.model, prompt, args.max_tokens)
                    return {**row, "index": index, "prompt_group": label,
                            "started_s": dispatched, "finished_s": time.perf_counter() - started}
                started = time.perf_counter()
                futures = [pool.submit(measured, i * 3 + j, label, prompt, started)
                           for i in range(args.requests) for j, (label, prompt) in enumerate(workloads)]
                rows = []
                for future in as_completed(futures):
                    row = future.result()
                    rows.append(row)
                    print(f"c={concurrency} {len(rows)}/{len(futures)}: {row['prompt_group']} {row['latency_s']:.3f}s", flush=True)
                elapsed = time.perf_counter() - started
            vram = monitor.stop() if monitor else None
            rows.sort(key=lambda row: row["index"])
            groups = [{"label": label, "prompt": prompt,
                       "summary": summary([r for r in rows if r["prompt_group"] == label], elapsed)}
                      for label, prompt in workloads]
            run = {"concurrency": concurrency, "warmup_requests": max(3, concurrency),
                   "overall": summary(rows, elapsed), "groups": groups, "samples": rows}
            if vram: run["vram"] = vram
            result["runs"].append(run)
            print(json.dumps({"concurrency": concurrency, **run["overall"]}, indent=2), flush=True)
            path.write_text(json.dumps(result, indent=2) + "\n")
        result["status"] = "completed"
    except BaseException as exc:
        result["status"] = "failed"
        result["error"] = str(exc)
        raise
    finally:
        path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
