# What the matched benchmark shows

The custom server's 16-client throughput was 197.25 output tokens/s, compared with 406.32 tokens/s for vLLM, on one RTX 2060. Both numbers are medians of three unprofiled runs of 60 requests each. The runs used localhost HTTP streaming, the same pinned Qwen model and tokenizer revision, fp16, identical prompt token IDs, greedy decoding, a 64-token maximum, and the same EOS behavior. Each run produced 1,800 output tokens without request failures. All 180 paired requests had identical generated token IDs. The three unique prompt lengths were 52, 172, and 652 tokens.

| Clients | Custom tokens/s median [range] | Custom p95 | vLLM tokens/s median [range] | vLLM p95 |
|---:|---:|---:|---:|---:|
| 1 | 42.89 [42.88–43.00] | 1.402 s | 69.20 [69.08–69.42] | 0.839 s |
| 4 | 120.47 [120.39–120.71] | 2.090 s | 197.05 [196.73–198.09] | 1.278 s |
| 8 | 156.09 [155.87–156.41] | 3.149 s | 294.40 [293.84–294.61] | 1.685 s |
| 16 | 197.25 [196.59–197.39] | 5.135 s | 406.32 [405.29–406.94] | 2.434 s |

The 16-client rows were measured first. The other concurrency levels were measured later, after the GPU warmed. Absolute rates differ from the October 2026 milestone runs; those earlier values remain in [MILESTONES.md](MILESTONES.md). The measured 16-client ratio is 2.06× for this workload, not a hardware-independent claim.

## One change isolates part of the gap

The custom engine enables math scaled-dot-product attention (SDPA) by default in [`server/main.py`](../server/main.py), and its prefill inherits that choice in [`server/paged_scheduler.py`](../server/paged_scheduler.py). Decode explicitly selects memory-efficient SDPA. Unprofiled worker counters attributed a median 4.179 seconds to 60 prefills and 4.775 seconds to 153 decode steps per approximately 9.13-second initial run.

A reversible wrapper changed only the prefill attention backend to memory-efficient SDPA. Three unprofiled 16-client repeats produced a median **217.50 tokens/s** (range 214.12–218.22), up **20.25 tokens/s or 10.26%** from the initial custom median. Median p95 latency fell from 5.135 to 4.609 seconds. Prefill time fell to 3.370 seconds while decode time stayed near 4.747 seconds. The 180 outputs still matched the baseline token IDs exactly. The experiment did not alter model weights, prompt IDs, scheduler, generation limit, EOS behavior, or output sampling. It is archived in the raw data and is **not applied to the production server**.

A return to the original backend produced 191.96 tokens/s median (188.58–195.83). That drift matters: the intervention's full range exceeds both original-backend ranges, but the exact percentage is not a clock-controlled estimate. Later telemetry showed higher temperatures and lower GPU clocks. No clock settings were changed.

## Worker traces identify the next test

PyTorch CPU/CUDA tracing was run in the actual custom GPU worker and in vLLM's actual engine worker, separately from the timing runs. The custom trace captured 9 prefills and 21 decodes, with active batches of 6–16. vLLM captured 44 model forwards, including 40 decode forwards. Tracing perturbed throughput, so no profiled latency is used in the table above.

The custom trace associated **216.75 ms of GPU copy kernels** with `reshape → clone → copy_` during decode: 1,176 launches, matching 21 steps × 28 layers × keys/values. This is consistent with expanding Qwen's two KV heads to twelve query heads before PyTorch attention. The copy kernels occupied about 32% of the custom trace's decode kernel time. KV index/gather kernels occupied another 26.58 ms. vLLM's trace showed native `paged_attention_v2_kernel` calls that read block tables directly, plus fused normalization, rotary, and activation kernels. The custom server's page allocator is real, but its attention path gathers pages into dense tensors first.

This identifies **KV-head expansion as the strongest measured decode overhead candidate**, not a proven explanation of the full vLLM gap. The prefill backend is the only factor changed in a controlled end-to-end test. Removing decode expansion requires a compatible grouped-query attention path and exact-output checks; it was not attempted in this investigation. GPU utilization and trace idle gaps alone do not establish a memory-bandwidth limit.

## Reproduce and inspect

[`bench/matched_2026-12-16.py`](../bench/matched_2026-12-16.py) implements the same HTTP SSE workload and writes an incremental JSON record after each repeat. Run the custom and vLLM servers separately using the commands in the [README](../README.md). Each record contains request counts, output IDs, prompt IDs when returned, elapsed wall time, latency, first nonempty text-token time, token arrival timestamps, health counters, and sampled whole-device peak VRAM. The aggregate definition is **successful output tokens divided by elapsed wall time from first submission to last completion**, excluding startup and warmup. p50/p95 use linear interpolation. Request latency includes server queueing but excludes waiting in the client executor. Observed inter-token intervals include HTTP flushing and client scheduling.

The [summary JSON](../bench/matched_2026-12-16-summary.json) gives repeat medians, ranges, TTFT, inter-token intervals, and peak VRAM. The [compressed raw JSON](../bench/matched_2026-12-16-raw.json.gz) contains initial baselines, the prefill intervention, and return controls. It also preserves every generated token ID. The [trace summary](../bench/matched_2026-12-16-trace-summary.json) records kernel counts and durations; full Chrome traces remain on the lab PC because the custom trace alone is 115 MB.

The first vLLM warmup attempt failed with connection refused during a server handoff; its failed record is outside the completed dataset. The completed retry had zero request failures. A later optional confirmation trace exited with `flock` code 75 because the server lock was occupied, so it contributes no measurement. The smallest recovery is to verify port 8000 and the lock are free before starting a new trace. No output mismatches were observed in the completed matched workload, but only three unique prompts were exercised.
