"""M3: demand-allocated KV pages, active-only attention and lossless CPU preemption."""
import asyncio
from collections import deque
from dataclasses import dataclass, field
import logging
import math
import os
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import DynamicCache

from server.main import Engine, GenerateRequest, MODEL_ID
from server.scheduler import Job, Scheduler as M2Scheduler, env_int

log = logging.getLogger(__name__)
BLOCK_SIZE = 16


def attention_footprint(jobs):
    # Dense SDPA views are temporary: bound their worst-case size as well as
    # persistent page storage for batches mixing very short and long prompts.
    return len(jobs) * max((j.inputs.shape[1] + j.request.max_tokens for j in jobs), default=0)


@dataclass(eq=False)
class PagedJob(Job):
    blocks: list = field(default_factory=list)
    swapped: list | None = None
    serial: int = 0
    force_preempt: bool = False
    preemptions: int = 0


class BlockPool:
    def __init__(self, model, num_blocks, device):
        c = model.config
        self.num_blocks = num_blocks
        self.heads = c.num_key_value_heads
        self.dim = c.hidden_size // c.num_attention_heads
        self.shape = (num_blocks * BLOCK_SIZE, self.heads, self.dim)
        self.keys = [torch.zeros(self.shape, dtype=torch.float16, device=device) for _ in range(c.num_hidden_layers)]
        self.values = [torch.zeros_like(k) for k in self.keys]
        self.free = deque(range(num_blocks))
        self.owners = {}
        self.peak_used = 0
        self.bytes = 2 * len(self.keys) * math.prod(self.shape) * 2
        self.device = device

    def ensure(self, job, tokens):
        needed = (tokens + BLOCK_SIZE - 1) // BLOCK_SIZE - len(job.blocks)
        if needed > len(self.free):
            return False
        for _ in range(max(0, needed)):
            block = self.free.popleft()
            assert block not in self.owners
            self.owners[block] = job.id
            job.blocks.append(block)
        self.peak_used = max(self.peak_used, len(self.owners))
        return True

    def release(self, job):
        for block in job.blocks:
            assert self.owners.pop(block) == job.id
            self.free.append(block)
        job.blocks.clear()

    def indexes(self, job, length):
        columns = torch.arange(length, device=self.device)
        table = torch.tensor(job.blocks, device=self.device)
        return table[columns // BLOCK_SIZE] * BLOCK_SIZE + columns % BLOCK_SIZE

    @torch.inference_mode()
    def store(self, job, cache):
        index = self.indexes(job, job.length)
        for layer, (key, value) in enumerate(cache.to_legacy_cache()):
            self.keys[layer][index] = key[0].transpose(0, 1)
            self.values[layer][index] = value[0].transpose(0, 1)

    @torch.inference_mode()
    def swap_out(self, job):
        index = self.indexes(job, job.length)
        # Copy exact fp16 KV values; do not recompute the already-emitted prefix.
        job.swapped = [(k[index].cpu(), v[index].cpu()) for k, v in zip(self.keys, self.values)]
        self.release(job)

    @torch.inference_mode()
    def swap_in(self, job):
        index = self.indexes(job, job.length)
        for layer, (key, value) in enumerate(job.swapped):
            self.keys[layer][index] = key.to(self.device)
            self.values[layer][index] = value.to(self.device)
        job.swapped = None

    def check(self, jobs):
        blocks = [b for j in jobs for b in j.blocks]
        assert len(blocks) == len(set(blocks)) == len(self.owners)
        assert set(blocks) == set(self.owners)
        assert len(self.free) + len(self.owners) == self.num_blocks
        assert not set(self.free) & set(self.owners)


class PagedCache(DynamicCache):
    """Translate block tables; gather a temporary active-length SDPA view.

    Persistent storage is paged. This is not a fused native paged-attention
    kernel: multi-request attention gathers valid pages into a compact tensor.
    """
    def __init__(self, pool):
        super().__init__()
        self.pool = pool

    def prepare(self, jobs, positions):
        self.jobs = jobs
        self.width = max(j.length for j in jobs) + 1
        self.contiguous = len(jobs) == 1 and all(b == jobs[0].blocks[0] + i for i, b in enumerate(jobs[0].blocks))
        if self.contiguous:
            self.start = jobs[0].blocks[0] * BLOCK_SIZE
            self.write = self.start + jobs[0].length
        else:
            width_blocks = (self.width + BLOCK_SIZE - 1) // BLOCK_SIZE
            tables = torch.tensor([j.blocks[:width_blocks] + [0] * max(0, width_blocks-len(j.blocks)) for j in jobs], device=self.pool.device)
            columns = torch.arange(self.width, device=self.pool.device)
            self.index = tables[:, columns // BLOCK_SIZE] * BLOCK_SIZE + columns % BLOCK_SIZE
            rows = torch.arange(len(jobs), device=self.pool.device)
            self.write = tables[rows, positions // BLOCK_SIZE] * BLOCK_SIZE + positions % BLOCK_SIZE

    def update(self, keys, values, layer_idx, cache_kwargs=None):
        k, v = self.pool.keys[layer_idx], self.pool.values[layer_idx]
        if self.contiguous:
            k[self.write] = keys[0, :, 0, :]
            v[self.write] = values[0, :, 0, :]
            return (k[self.start:self.start+self.width].transpose(0, 1)[None],
                    v[self.start:self.start+self.width].transpose(0, 1)[None])
        k[self.write] = keys[:, :, 0, :]
        v[self.write] = values[:, :, 0, :]
        return k[self.index].permute(0, 2, 1, 3), v[self.index].permute(0, 2, 1, 3)

    def get_seq_length(self, layer_idx=0, cache_position=None):
        return 0


class PagedEngine:
    def __init__(self, max_batch_size, max_seq_len, num_blocks):
        self.engine = Engine()
        self.model, self.tokenizer, self.device = self.engine.model, self.engine.tokenizer, self.engine.device
        self.max_batch_size, self.max_seq_len = max_batch_size, max_seq_len
        c = self.model.config
        estimated = 2*c.num_hidden_layers*num_blocks*16*c.num_key_value_heads*(c.hidden_size//c.num_attention_heads)*2
        if estimated + 1024**3 > torch.cuda.mem_get_info(self.device)[0]:
            raise RuntimeError('KV pool would leave less than 1 GiB GPU headroom')
        self.pool = BlockPool(self.model, num_blocks, self.device)
        self.cache = PagedCache(self.pool)
        self.decode_calls = self.prefill_calls = self.max_active = 0
        self.cache_bytes = self.pool.bytes

    def choose(self, logits, jobs):
        # One GPU-to-host synchronization for finite checking and greedy tokens.
        tokens = torch.where(torch.isfinite(logits).all(dim=-1), logits.argmax(-1), -1).tolist()
        if -1 in tokens:
            raise FloatingPointError('Nonfinite model logits')
        for index, job in enumerate(jobs):
            if job.request.temperature > 0:
                x = logits[index].float()
                probs = torch.softmax((x-x.max()) / max(job.request.temperature, 1e-30), -1)
                tokens[index] = torch.multinomial(probs, 1).item()
        return tokens

    @torch.inference_mode()
    def prefill(self, job):
        inputs = job.inputs.to(self.device)
        out = self.model(input_ids=inputs, use_cache=True, logits_to_keep=1)
        job.length = inputs.shape[1]
        self.pool.store(job, out.past_key_values)
        self.prefill_calls += 1
        return self.choose(out.logits[:, -1, :], [job])[0]

    @torch.inference_mode()
    @sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)
    def decode(self, jobs):
        metadata = torch.tensor([[j.ids[-1] for j in jobs], [j.length for j in jobs]], device=self.device)
        positions = metadata[1]
        self.cache.prepare(jobs, positions)
        mask = (torch.arange(self.cache.width, device=self.device)[None, :] <= positions[:, None])[:, None, None, :]
        out = self.model(input_ids=metadata[0, :, None], position_ids=positions[:, None],
                         cache_position=torch.zeros(1, dtype=torch.long, device=self.device),
                         attention_mask={'full_attention': mask}, past_key_values=self.cache,
                         use_cache=True, logits_to_keep=1)
        tokens = self.choose(out.logits[:, -1, :], jobs)
        for job in jobs:
            job.length += 1
        self.decode_calls += 1
        self.max_active = max(self.max_active, len(jobs))
        return tokens


class Scheduler(M2Scheduler):
    """FIFO admission with reserve; youngest-first lossless swap preemption."""
    def __init__(self, max_batch_size=None, max_seq_len=None, num_blocks=None):
        super().__init__(max_batch_size=8, max_seq_len=max_seq_len)
        self.max_batch_size = max_batch_size or env_int('MAX_BATCH_SIZE', 128, 1, 256)
        self.num_blocks = num_blocks or env_int('KV_NUM_BLOCKS', 1024, 1, 4096)
        self.reserve = env_int('KV_RESERVE_TOKENS', 32, 1, 512)
        self.attention_budget = env_int('MAX_ATTENTION_TOKENS', 32768, 2048, 32768)
        self.preemptions = 0
        self.serial = 0
        self.admission_paused = False
        self.preemption_log = []
        self.decode_wall_s = 0.0
        self.prefill_wall_s = 0.0
        self.oom_retries = 0

    async def start(self):
        try:
            self.engine = await self.gpu(PagedEngine, self.max_batch_size, self.max_seq_len, self.num_blocks)
        except BaseException:
            self.worker.shutdown(wait=True)
            raise
        self.task = asyncio.create_task(self.run(), name='paged-batching')

    def submit(self, request):
        if self.closed or self.failure:
            raise RuntimeError(self.failure or 'Scheduler is shutting down')
        if len(self.queue) >= self.max_queue:
            raise OverflowError('Request queue is full')
        inputs = self.engine.engine.encode(request.prompt)
        if inputs.shape[1] + request.max_tokens > self.max_seq_len:
            raise ValueError(f'Chat-formatted prompt plus max_tokens exceeds {self.max_seq_len} tokens')
        # Reject requests which can never complete even with the entire pool.
        if math.ceil((inputs.shape[1]+request.max_tokens)/16) > self.num_blocks:
            raise ValueError('Request exceeds the entire KV block pool capacity')
        future = asyncio.get_running_loop().create_future()
        future.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
        self.serial += 1
        job = PagedJob(request, inputs, asyncio.Queue(maxsize=request.max_tokens+2), future, serial=self.serial)
        self.queue.append(job)
        self.wakeup.set()
        return job

    def release(self, job):
        if job in self.running:
            self.running.remove(job)
        self.engine.pool.release(job)
        job.swapped = None
        self.admission_paused = False

    def drop_cancelled(self):
        for job in list(self.running):
            if job.cancelled:
                self.release(job);job.result.cancel();self.cancelled += 1
        kept = deque()
        while self.queue:
            job = self.queue.popleft()
            if job.cancelled:
                self.release(job);job.result.cancel();self.cancelled += 1
            else:
                kept.append(job)
        self.queue = kept

    async def preempt(self, job, reason):
        before = len(job.blocks)
        await self.gpu(self.engine.pool.swap_out, job)
        self.running.remove(job)
        self.queue.appendleft(job)
        job.force_preempt = False
        job.preemptions += 1
        self.preemptions += 1
        self.admission_paused = True
        self.preemption_log.append({'serial':job.serial, 'reason':reason, 'output_tokens':len(job.ids), 'freed_blocks':before})
        # Bound diagnostics in a long-running server.
        self.preemption_log = self.preemption_log[-100:]

    async def run(self):
        try:
            while not self.closed:
                self.drop_cancelled()
                for job in list(self.running):
                    if job.force_preempt:
                        await self.preempt(job, 'forced_test')
                if not self.running and not self.queue:
                    self.wakeup.clear();await self.wakeup.wait();continue
                # A preempted job waits until a completion frees capacity (or
                # it is the only job left), preventing immediate swap thrashing.
                admissions = 1 if self.running else self.max_batch_size
                if self.admission_paused and self.running:
                    admissions = 0
                for _ in range(admissions):
                    if not self.queue or len(self.running) >= self.max_batch_size:
                        break
                    job = self.queue[0]
                    if attention_footprint(self.running + [job]) > self.attention_budget:
                        break
                    length = job.length if job.swapped is not None else job.inputs.shape[1]
                    remaining = job.request.max_tokens - len(job.ids)
                    desired = min(self.max_seq_len, length + min(self.reserve, remaining))
                    if not self.engine.pool.ensure(job, desired):
                        break
                    self.queue.popleft()
                    if self.running:self.admitted_while_running += 1
                    self.running.append(job)
                    started = time.perf_counter()
                    if job.swapped is not None:
                        await self.gpu(self.engine.pool.swap_in, job)
                        self.admission_paused = False
                    else:
                        token = await self.gpu(self.engine.prefill, job)
                        if not job.cancelled:self.deliver(job, token)
                    self.prefill_wall_s += time.perf_counter()-started
                self.drop_cancelled()
                while self.running:
                    needed = sum(max(0, math.ceil((j.length+1)/16)-len(j.blocks)) for j in self.running)
                    if needed <= len(self.engine.pool.free):break
                    youngest = max(self.running, key=lambda j:j.serial)
                    await self.preempt(youngest, 'block_pressure')
                if self.running:
                    jobs = list(self.running)
                    for job in jobs:assert self.engine.pool.ensure(job, job.length+1)
                    started = time.perf_counter()
                    oom = False
                    try:
                        tokens = await self.gpu(self.engine.decode, jobs)
                    except torch.cuda.OutOfMemoryError:
                        oom = True
                    if oom:
                        self.oom_retries += 1
                        if len(jobs) <= 1 or self.oom_retries > 3:
                            raise RuntimeError('Decode CUDA OOM persisted after bounded preemption retries')
                        # An incomplete forward may have written the current
                        # position in some layers. Length has not advanced;
                        # retry overwrites it, while swap copies only past KV.
                        await self.gpu(torch.cuda.empty_cache)
                        await self.preempt(max(self.running, key=lambda j:j.serial), 'cuda_oom')
                        continue
                    self.oom_retries = 0
                    self.decode_wall_s += time.perf_counter()-started
                    for job, token in zip(jobs, tokens):
                        if not job.cancelled:self.deliver(job, token)
                await asyncio.sleep(0)
        except Exception as exc:
            log.exception('Paged scheduler failed');self.failure = str(exc)
        finally:
            for job in self.running + list(self.queue):
                self.engine.pool.release(job);job.swapped = None
                if not job.result.done():
                    message = self.failure or 'Scheduler stopped'
                    job.events.put_nowait({'type':'error','error':message})
                    job.result.set_exception(RuntimeError(message))
            self.running.clear();self.queue.clear()

    def stats(self):
        return {'status':'error' if self.failure else 'ok','failure':self.failure,
                'running':len(self.running),'queued':len(self.queue),
                'max_batch_size':self.max_batch_size,'max_seq_len':self.max_seq_len,
                'max_attention_tokens':self.attention_budget,'block_size':16,'total_blocks':self.num_blocks,'free_blocks':len(self.engine.pool.free),
                'used_blocks':len(self.engine.pool.owners),'peak_used_blocks':self.engine.pool.peak_used,
                'kv_cache_bytes':self.engine.pool.bytes,'preemptions':self.preemptions,
                'preemption_log':self.preemption_log,'decode_steps':self.engine.decode_calls,
                'prefills':self.engine.prefill_calls,'max_active_observed':self.engine.max_active,
                'admitted_while_running':self.admitted_while_running,'completed':self.completed,'cancelled':self.cancelled,
                'decode_wall_s':self.decode_wall_s,'prefill_wall_s':self.prefill_wall_s,
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(self.engine.device),
                'peak_reserved_bytes':torch.cuda.max_memory_reserved(self.engine.device)}
