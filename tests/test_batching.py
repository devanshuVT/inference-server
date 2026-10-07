"""GPU integration test. Stop servers first; run: PYTHONPATH=. .venv/bin/python tests/test_batching.py."""
import asyncio
import json
from pathlib import Path
import unittest
import torch

from server.main import GenerateRequest
from server.scheduler import Scheduler

PROMPTS = [
    'Explain what a radio antenna does in two sentences.',
    'Count from one to twenty, separated by commas.',
    'What is the capital of France? Answer in one sentence.',
    'Explain QPSK modulation to a beginner in a paragraph.',
    'Write a Python function to compute the first ten Fibonacci numbers.',
    'Context: Radio signals carry information over the air. ' * 12 + 'Write 100 useful radio facts.',
    'Context: Radio signals carry information over the air. ' * 60 + 'Write 100 useful radio facts.',
    'Écris deux phrases en français sur les antennes radio et les signaux électromagnétiques.',
]


class BatchingCorrectness(unittest.IsolatedAsyncioTestCase):
    async def test_greedy_solo_matches_eight_mixed_prompts(self):
        scheduler = Scheduler(max_batch_size=8, max_seq_len=2048)
        await scheduler.start()
        report = {'status': 'running', 'prompts': PROMPTS, 'mismatches': []}
        try:
            solo = []
            for prompt in PROMPTS:
                job = scheduler.submit(GenerateRequest(prompt=prompt, max_tokens=48))
                result = await asyncio.wait_for(asyncio.shield(job.result), 60)
                solo.append({'ids': list(job.ids), 'text': result['text']})
            jobs = [scheduler.submit(GenerateRequest(prompt=p, max_tokens=48)) for p in PROMPTS]
            results = await asyncio.wait_for(asyncio.gather(*(j.result for j in jobs)), 90)
            report['solo'] = solo
            report['batched'] = [{'ids': j.ids, 'text': r['text']} for j, r in zip(jobs, results)]
            for index, (before, after) in enumerate(zip(solo, report['batched'])):
                if before != after:
                    first = next((i for i, (a, b) in enumerate(zip(before['ids'], after['ids'])) if a != b),
                                 min(len(before['ids']), len(after['ids'])))
                    report['mismatches'].append({'prompt_index': index, 'first_differing_token': first,
                                                 'solo': before, 'batched': after})
            report['scheduler'] = scheduler.stats()
            self.assertEqual(scheduler.engine.max_active, 8, 'Test never exercised an actual batch of eight')
            self.assertEqual(report['mismatches'], [], json.dumps(report['mismatches'], ensure_ascii=False))
            # An arrival joins before an existing 64-token request completes.
            long_job = scheduler.submit(GenerateRequest(prompt='Write a long numbered list of 100 radio facts.', max_tokens=64))
            await asyncio.wait_for(long_job.events.get(), 10)
            newcomer = scheduler.submit(GenerateRequest(prompt='Say hello.', max_tokens=8))
            await asyncio.wait_for(newcomer.result, 30)
            self.assertFalse(long_job.result.done(), 'New arrival waited for the entire running request')
            await asyncio.wait_for(long_job.result, 30)
            # Cancellation returns a slot, and a one-token request completes normally.
            cancel_job = scheduler.submit(GenerateRequest(prompt='Write 100 radio facts.', max_tokens=512))
            await asyncio.wait_for(cancel_job.events.get(), 10)
            scheduler.cancel(cancel_job)
            tiny = scheduler.submit(GenerateRequest(prompt='Hello', max_tokens=1))
            await asyncio.wait_for(tiny.result, 30)
            await asyncio.sleep(.05)
            self.assertTrue(cancel_job.result.cancelled())
            self.assertEqual(len(tiny.ids), 1)
            # Exercise all slots with nearly full contexts, including one cached
            # decode at the configured sequence boundary. Measure real VRAM.
            repetitions = 2000
            for _ in range(3):
                boundary_prompt = 'radio ' * repetitions
                length = scheduler.engine.engine.encode(boundary_prompt).shape[1]
                if length == 2046:
                    break
                repetitions += 2046 - length
            self.assertEqual(length, 2046)
            boundary = [scheduler.submit(GenerateRequest(prompt=boundary_prompt, max_tokens=2)) for _ in range(8)]
            await asyncio.wait_for(asyncio.gather(*(j.result for j in boundary)), 90)
            report['boundary_test'] = {'requests': 8, 'prompt_tokens': length, 'max_tokens': 2,
                                       'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                                       'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
            with self.assertRaises(ValueError):
                scheduler.submit(GenerateRequest(prompt=boundary_prompt, max_tokens=3))
            report['status'] = 'passed'
            report['scheduler'] = scheduler.stats()
        except BaseException as exc:
            report['status'] = 'failed'
            report['error'] = str(exc)
            raise
        finally:
            await scheduler.close()
            path = Path('tests/batching_result.json')
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
            print(json.dumps({'status': report['status'], 'mismatches': report['mismatches'],
                              'max_active': scheduler.engine.max_active}), flush=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
