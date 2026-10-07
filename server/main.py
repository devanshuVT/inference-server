"""Single-GPU, single-request inference with an explicit past_key_values loop."""
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import time

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / ".cache"))

import anyio
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
MODEL_REVISION = os.getenv("MODEL_REVISION", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
DEVICE = os.getenv("DEVICE", "cuda:0")
MAX_CONTEXT = 2048


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    prompt: str = Field(min_length=1, max_length=32000)
    max_tokens: int = Field(default=64, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    stream: bool = False


class Engine:
    def __init__(self):
        if not DEVICE.startswith("cuda:") or not torch.cuda.is_available():
            raise RuntimeError("A CUDA device is required; use DEVICE=cuda:0 (no CPU fallback).")
        self.device = torch.device(DEVICE)
        torch.cuda.set_device(self.device)
        # Math SDPA accumulates attention in fp32, avoiding Qwen fp16 QK overflow.
        # Weights and KV cache remain fp16; neither FlashAttention nor bf16 is used.
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.float16, attn_implementation="sdpa",
            low_cpu_mem_usage=True, trust_remote_code=False,
        ).to(self.device).eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])

    def encode(self, prompt):
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True, return_tensors="pt",
        )


class Decode:
    def __init__(self, engine, req, inputs):
        self.engine, self.req = engine, req
        self.inputs = inputs.to(engine.device)
        self.prompt_tokens = inputs.shape[1]
        self.mask = torch.ones_like(self.inputs)
        self.cache = None
        self.ids = []
        self.emitted = ""
        self.finished = False
        self.reason = "length"
        self.first_token_s = None
        self.started = time.perf_counter()

    @torch.inference_mode()
    def step(self):
        # Decorate each step, not a generator spanning yields/worker threads.
        output = self.engine.model(
            input_ids=self.inputs, attention_mask=self.mask,
            past_key_values=self.cache, use_cache=True,
        )
        self.cache = output.past_key_values
        logits = output.logits[:, -1, :].float()
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("Model produced nonfinite logits")
        if self.req.temperature == 0:
            token = logits.argmax(dim=-1, keepdim=True)
        else:
            token = torch.multinomial(torch.softmax(logits / self.req.temperature, dim=-1), 1)
        token_id = token.item()  # Synchronizes CUDA before recording token latency.
        if self.first_token_s is None:
            self.first_token_s = time.perf_counter() - self.started
        self.ids.append(token_id)
        self.finished = token_id in self.engine.eos or len(self.ids) >= self.req.max_tokens
        if token_id in self.engine.eos:
            self.reason = "stop"
        decoded = self.engine.tokenizer.decode(
            self.ids, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )
        # A token can contain only part of a multibyte character.
        stable = decoded if self.finished else decoded.rstrip("\ufffd")
        delta = stable[len(self.emitted):]
        self.emitted = stable
        self.inputs = token
        self.mask = torch.cat((self.mask, self.mask.new_ones((1, 1))), dim=1)
        return {"type": "token", "text": delta, "token_id": token_id}

    def result(self):
        elapsed = time.perf_counter() - self.started
        return {
            "text": self.emitted, "model": MODEL_ID, "finish_reason": self.reason,
            "usage": {"prompt_tokens": self.prompt_tokens, "completion_tokens": len(self.ids)},
            "metrics": {"latency_s": elapsed, "ttft_s": self.first_token_s,
                        "tokens_per_second": len(self.ids) / elapsed},
        }

    def close(self):
        self.cache = self.inputs = self.mask = None


@asynccontextmanager
async def lifespan(app):
    app.state.engine = await asyncio.to_thread(Engine)
    app.state.lock = asyncio.Lock()
    yield
    del app.state.engine
    torch.cuda.empty_cache()


app = FastAPI(title="Milestone 1 inference server", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL_ID, "device": DEVICE,
            "dtype": "float16", "busy": app.state.lock.locked(), "max_context": MAX_CONTEXT}


@app.post("/generate")
async def generate(req: GenerateRequest):
    engine = app.state.engine
    inputs = engine.encode(req.prompt)
    if inputs.shape[1] + req.max_tokens > MAX_CONTEXT:
        raise HTTPException(422, "Chat-formatted prompt plus max_tokens exceeds 2048 tokens.")

    async def stream():
        async with app.state.lock:
            decoder = Decode(engine, req, inputs)
            try:
                while not decoder.finished:
                    # Shield the in-flight GPU step on disconnect; keep the lock
                    # until it completes so another request cannot overlap it.
                    task = asyncio.create_task(asyncio.to_thread(decoder.step))
                    try:
                        event = await asyncio.shield(task)
                    except asyncio.CancelledError:
                        with anyio.CancelScope(shield=True):
                            await task
                        raise
                    yield "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"
                yield "data: " + json.dumps({"type": "done", **decoder.result()}) + "\n\n"
                yield "data: [DONE]\n\n"
            except FloatingPointError:
                yield 'data: {"type":"error","error":"Nonfinite model logits"}\n\n'
            except torch.cuda.OutOfMemoryError:
                yield 'data: {"type":"error","error":"GPU out of memory"}\n\n'
            finally:
                decoder.close()

    if req.stream:
        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    def complete():
        decoder = Decode(engine, req, inputs)
        try:
            while not decoder.finished:
                decoder.step()
            return decoder.result()
        finally:
            decoder.close()

    async with app.state.lock:
        task = asyncio.create_task(asyncio.to_thread(complete))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise
        except FloatingPointError as exc:
            raise HTTPException(503, "Nonfinite model logits") from exc
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise HTTPException(503, "GPU out of memory; reduce prompt/output length.") from exc
