"""Milestone 3 API; Milestone 1 remains available as server.main:app."""
import asyncio
from contextlib import asynccontextmanager
import json

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from server.main import DEVICE, GenerateRequest, MODEL_ID
from server.paged_scheduler import Scheduler


@asynccontextmanager
async def lifespan(app):
    scheduler = Scheduler()
    await scheduler.start()
    app.state.scheduler = scheduler
    yield
    await scheduler.close()


app = FastAPI(title="Milestone 3 continuous batching", lifespan=lifespan)


@app.get('/health')
async def health():
    stats = app.state.scheduler.stats()
    return JSONResponse({**stats, "model": MODEL_ID, "device": DEVICE, "dtype": "float16"},
                        status_code=503 if stats['failure'] else 200)


@app.post('/generate')
async def generate(body: GenerateRequest, request: Request):
    scheduler = app.state.scheduler
    try:
        job = scheduler.submit(body)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except OverflowError as exc:
        raise HTTPException(429, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc

    async def stream():
        try:
            while True:
                event = await job.events.get()
                yield 'data: ' + json.dumps(event, ensure_ascii=False) + '\n\n'
                if event['type'] == 'error':
                    break
                if event['type'] == 'done':
                    yield 'data: [DONE]\n\n'
                    break
        finally:
            if not job.result.done():
                scheduler.cancel(job)

    if body.stream:
        return StreamingResponse(stream(), media_type='text/event-stream',
                                 headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})
    try:
        while not job.result.done():
            if await request.is_disconnected():
                scheduler.cancel(job)
                raise HTTPException(499, 'Client disconnected')
            await asyncio.wait([job.result], timeout=0.05)
        return job.result.result()
    except asyncio.CancelledError:
        scheduler.cancel(job)
        raise
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
