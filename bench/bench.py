#!/usr/bin/env python3
"""Sequential SSE benchmark; same chat prompts and output limit on both backends."""
import argparse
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


def summary(rows):
    return {"requests": len(rows),
            "latency_p50_s": percentile([r["latency_s"] for r in rows], .5),
            "latency_p95_s": percentile([r["latency_s"] for r in rows], .95),
            "ttft_p50_s": percentile([r["ttft_s"] for r in rows], .5),
            "ttft_p95_s": percentile([r["ttft_s"] for r in rows], .95),
            "tokens_per_second": sum(r["completion_tokens"] for r in rows) / sum(r["latency_s"] for r in rows),
            "mean_prompt_tokens": statistics.mean(r["prompt_tokens"] for r in rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["custom", "vllm"], default="custom")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--requests", type=int, default=20, help="Measured requests PER prompt length")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--output", default="bench/results.json")
    args = parser.parse_args()
    if args.requests < 1:
        parser.error("--requests must be positive")
    result = {"status": "completed", "backend": args.backend, "model": args.model,
              "timestamp": datetime.now(timezone.utc).isoformat(), "max_tokens": args.max_tokens,
              "temperature": 0, "concurrency": 1, "warmup_per_length": 1,
              "method": "TTFT=first nonempty SSE text; throughput=output tokens / full HTTP latency; 20 requests per length by default",
              "groups": []}
    all_rows = []
    for label, repetitions in [("short", 0), ("medium", 12), ("long", 60)]:
        prompt = ("Context: Radio signals carry information over the air. " * repetitions
                  + "Write a numbered list of 100 useful facts about radio communication. Keep going until the list is complete.")
        request(args.url, args.backend, args.model, prompt, args.max_tokens)
        rows = []
        for index in range(args.requests):
            row = request(args.url, args.backend, args.model, prompt, args.max_tokens)
            rows.append(row)
            print(f"{label} {index+1}/{args.requests}: {row['tokens_per_second']:.2f} tok/s, {row['latency_s']:.3f}s", flush=True)
        result["groups"].append({"label": label, "prompt": prompt, "summary": summary(rows), "samples": rows})
        all_rows.extend(rows)
    result["overall"] = summary(all_rows)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    main()
