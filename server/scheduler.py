"""Continuous batching with fixed fp16 KV slots and one GPU worker.

One model forward advances every active decode row. Padding keeps GEMM and
attention shapes unchanged between solo and batched decoding. Prefills are
performed one request at a time between decode steps to bound temporary memory.
"""
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import logging
import os
import time
import uuid

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import DynamicCache

from server.main import Engine, GenerateRequest, MODEL_ID

log = logging.getLogger(__name__)


def env_int(name, default, minimum, maximum):
    value = int(os.getenv(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return value


@dataclass(eq=False)
class Job:
    request: GenerateRequest
    inputs: torch.Tensor
    events: asyncio.Queue
    result: asyncio.Future
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    submitted: float = field(default_factory=time.perf_counter)
    slot: int = -1
    length: int = 0
    ids: list = field(default_factory=list)
    text: str = ""
    first_token_s: float | None = None
    cancelled: bool = False


class SlotCache(DynamicCache):
    """Static [slots, KV heads, max sequence, head dimension] storage per layer.

    RoPE uses each row's logical position. An explicit 4-D attention mask hides
    unused cache positions. No row ever attends to another row's keys/values.
    """
    def __init__(self, model, slots, max_seq_len, device):
        super().__init__()
        config = model.config
        heads = config.num_key_value_heads
        dim = config.hidden_size // config.num_attention_heads
        shape = (slots, heads, max_seq_len, dim)
        self.slot_keys = [torch.zeros(shape, dtype=torch.float16, device=device)
                          for _ in range(config.num_hidden_layers)]
        self.slot_values = [torch.zeros_like(k) for k in self.slot_keys]
        self.rows = torch.arange(slots, device=device)
        self.positions = torch.zeros(slots, dtype=torch.long, device=device)
        self.max_seq_len = max_seq_len

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        self.slot_keys[layer_idx][self.rows, :, self.positions, :] = key_states[:, :, 0, :]
        self.slot_values[layer_idx][self.rows, :, self.positions, :] = value_states[:, :, 0, :]
        return self.slot_keys[layer_idx], self.slot_values[layer_idx]

    def get_seq_length(self, layer_idx=0, cache_position=None):
        # The caller supplies logical position_ids and a complete attention mask.
        return 0

    def get_max_cache_shape(self, layer_idx=0):
        return self.max_seq_len

    def store_prefill(self, slot, cache):
        for index, (keys, values) in enumerate(cache.to_legacy_cache()):
            length = keys.shape[-2]
            self.slot_keys[index][slot, :, :length, :].copy_(keys[0])
            self.slot_values[index][slot, :, :length, :].copy_(values[0])


class BatchEngine:
    def __init__(self, max_batch_size, max_seq_len):
        self.engine = Engine()
        self.model = self.engine.model
        self.tokenizer = self.engine.tokenizer
        self.device = self.engine.device
        self.max_batch_size, self.max_seq_len = max_batch_size, max_seq_len
        c = self.model.config
        self.cache_bytes = (2 * c.num_hidden_layers * max_batch_size * c.num_key_value_heads
                            * max_seq_len * (c.hidden_size // c.num_attention_heads) * 2)
        free, _ = torch.cuda.mem_get_info(self.device)
        if self.cache_bytes + 1024**3 > free:
            raise RuntimeError("Insufficient GPU headroom: lower MAX_BATCH_SIZE or MAX_SEQ_LEN")
        self.cache = SlotCache(self.model, max_batch_size, max_seq_len, self.device)
        self.columns = torch.arange(max_seq_len, device=self.device)[None, :]
        self.decode_calls = 0
        self.prefill_calls = 0
        self.max_active = 0

    def choose(self, logits, jobs):
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("Model produced nonfinite logits")
        greedy = logits.argmax(dim=-1).tolist()
        tokens = []
        for row, job in enumerate(jobs):
            if job.request.temperature == 0:
                tokens.append(greedy[row])
            else:
                probs = torch.softmax(logits[row] / job.request.temperature, dim=-1)
                tokens.append(torch.multinomial(probs, 1).item())
        return tokens

    @torch.inference_mode()
    def prefill(self, job):
        inputs = job.inputs.to(self.device)
        output = self.model(input_ids=inputs, use_cache=True, logits_to_keep=1)
        self.cache.store_prefill(job.slot, output.past_key_values)
        job.length = inputs.shape[1]
        self.prefill_calls += 1
        return self.choose(output.logits[:, -1, :].float(), [job])[0]

    @torch.inference_mode()
    @sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)
    def decode(self, jobs):
        positions = [0] * self.max_batch_size
        tokens = [self.tokenizer.pad_token_id or self.tokenizer.eos_token_id] * self.max_batch_size
        for job in jobs:
            assert job.length < self.max_seq_len
            positions[job.slot] = job.length
            tokens[job.slot] = job.ids[-1]
        pos = torch.tensor(positions, dtype=torch.long, device=self.device)
        self.cache.positions = pos
        # A fixed KV width and fixed row count keep decode math independent of
        # which other requests are present. Empty slots are computed but ignored.
        mask = (self.columns <= pos[:, None])[:, None, None, :]
        output = self.model(
            input_ids=torch.tensor(tokens, device=self.device)[:, None],
            position_ids=pos[:, None], cache_position=torch.zeros(1, dtype=torch.long, device=self.device),
            attention_mask={"full_attention": mask}, past_key_values=self.cache,
            use_cache=True, logits_to_keep=1,
        )
        logits = output.logits[[j.slot for j in jobs], -1, :].float()
        sampled = self.choose(logits, jobs)
        for job in jobs:
            job.length += 1
        self.decode_calls += 1
        self.max_active = max(self.max_active, len(jobs))
        return sampled


class Scheduler:
    def __init__(self, max_batch_size=None, max_seq_len=None):
        self.max_batch_size = max_batch_size or env_int("MAX_BATCH_SIZE", 8, 1, 16)
        self.max_seq_len = max_seq_len or env_int("MAX_SEQ_LEN", 2048, 64, 2048)
        self.max_queue = env_int("MAX_QUEUE_SIZE", 128, 1, 4096)
        self.queue = deque()
        self.running = []
        self.free_slots = list(range(self.max_batch_size))
        self.wakeup = asyncio.Event()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="batch-gpu")
        self.task = None
        self.closed = False
        self.admitted_while_running = 0
        self.completed = 0
        self.cancelled = 0
        self.failure = None

    async def gpu(self, func, *args):
        return await asyncio.get_running_loop().run_in_executor(self.worker, func, *args)

    async def start(self):
        try:
            self.engine = await self.gpu(BatchEngine, self.max_batch_size, self.max_seq_len)
        except BaseException:
            self.worker.shutdown(wait=True)
            raise
        self.task = asyncio.create_task(self.run(), name="continuous-batching")

    def submit(self, request):
        if self.closed or self.failure:
            raise RuntimeError(self.failure or "Scheduler is shutting down")
        if len(self.queue) >= self.max_queue:
            raise OverflowError("Request queue is full")
        inputs = self.engine.engine.encode(request.prompt)
        if inputs.shape[1] + request.max_tokens > self.max_seq_len:
            raise ValueError(f"Chat-formatted prompt plus max_tokens exceeds {self.max_seq_len} tokens")
        future = asyncio.get_running_loop().create_future()
        # A stream may consume only events; still retrieve exceptions to avoid
        # 'Future exception was never retrieved' on disconnect/error.
        future.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
        job = Job(request, inputs, asyncio.Queue(maxsize=request.max_tokens + 2), future)
        self.queue.append(job)
        self.wakeup.set()
        return job

    def cancel(self, job):
        job.cancelled = True
        self.wakeup.set()

    def release(self, job):
        if job in self.running:
            self.running.remove(job)
        if job.slot >= 0:
            self.free_slots.append(job.slot)
            self.free_slots.sort()
            job.slot = -1

    def deliver(self, job, token):
        now = time.perf_counter()
        if job.first_token_s is None:
            job.first_token_s = now - job.submitted
        job.ids.append(token)
        finished = token in self.engine.engine.eos or len(job.ids) >= job.request.max_tokens
        text = self.engine.tokenizer.decode(job.ids, skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)
        stable = text if finished else text.rstrip("\ufffd")
        event = {"type": "token", "token_id": token, "text": stable[len(job.text):]}
        job.text = stable
        job.events.put_nowait(event)
        if finished:
            elapsed = now - job.submitted
            result = {"text": job.text, "model": MODEL_ID, "request_id": job.id,
                      "finish_reason": "stop" if token in self.engine.engine.eos else "length",
                      "usage": {"prompt_tokens": job.inputs.shape[1], "completion_tokens": len(job.ids)},
                      "metrics": {"latency_s": elapsed, "ttft_s": job.first_token_s,
                                  "tokens_per_second": len(job.ids) / elapsed}}
            job.events.put_nowait({"type": "done", **result})
            job.result.set_result(result)
            self.completed += 1
            self.release(job)

    def drop_cancelled(self):
        for job in list(self.running):
            if job.cancelled:
                self.release(job)
                job.result.cancel()
                self.cancelled += 1
        kept = deque()
        while self.queue:
            job = self.queue.popleft()
            if job.cancelled:
                job.result.cancel()
                self.cancelled += 1
            else:
                kept.append(job)
        self.queue = kept

    async def run(self):
        try:
            while not self.closed:
                self.drop_cancelled()
                if not self.running and not self.queue:
                    self.wakeup.clear()
                    await self.wakeup.wait()
                    continue
                # Admit at most one prefill between decode steps while busy;
                # when idle, collect ready requests into all available slots.
                admissions = 1 if self.running else len(self.free_slots)
                for _ in range(admissions):
                    if not self.queue or not self.free_slots:
                        break
                    job = self.queue.popleft()
                    if job.cancelled:
                        job.result.cancel()
                        continue
                    if self.running:
                        self.admitted_while_running += 1
                    job.slot = self.free_slots.pop(0)
                    self.running.append(job)
                    token = await self.gpu(self.engine.prefill, job)
                    if not job.cancelled:
                        self.deliver(job, token)
                self.drop_cancelled()
                if self.running:
                    jobs = list(self.running)
                    tokens = await self.gpu(self.engine.decode, jobs)
                    for job, token in zip(jobs, tokens):
                        if not job.cancelled:
                            self.deliver(job, token)
                await asyncio.sleep(0)  # New arrivals/cancellations get a turn.
        except Exception as exc:
            log.exception("Batch scheduler failed")
            self.failure = str(exc)
        finally:
            for job in self.running + list(self.queue):
                if not job.result.done():
                    error = self.failure or "Scheduler stopped"
                    job.events.put_nowait({"type": "error", "error": error})
                    job.result.set_exception(RuntimeError(error))
            self.queue.clear()
            self.running.clear()

    def stats(self):
        return {"status": "error" if self.failure else "ok", "failure": self.failure,
                "running": len(self.running), "queued": len(self.queue),
                "max_batch_size": self.max_batch_size, "max_seq_len": self.max_seq_len,
                "kv_cache_bytes": self.engine.cache_bytes,
                "decode_attention": "efficient_sdpa", "prefill_attention": "math_sdpa",
                "max_active_observed": self.engine.max_active,
                "decode_steps": self.engine.decode_calls, "prefills": self.engine.prefill_calls,
                "admitted_while_running": self.admitted_while_running,
                "completed": self.completed, "cancelled": self.cancelled}

    async def close(self):
        self.closed = True
        self.wakeup.set()
        if self.task:
            await self.task
        self.worker.shutdown(wait=True)
