"""Real-GPU M3 tests; run while all servers are stopped."""
import asyncio
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
import torch

from server.main import GenerateRequest
from server.paged_scheduler import Scheduler, attention_footprint

PROMPTS = runpy.run_path('tests/test_batching.py')['PROMPTS']


class PagedTests(unittest.IsolatedAsyncioTestCase):
    async def test_paging(self):
        s = Scheduler(max_batch_size=32, num_blocks=1024)
        await s.start()
        report = {'status':'running','mismatches':[]}
        def no_leaks():
            s.engine.pool.check([])
            self.assertEqual(len(s.engine.pool.free),s.num_blocks)
        async def finish(job):
            result = await asyncio.wait_for(asyncio.shield(job.result),120)
            return {'ids':list(job.ids),'text':result['text']}
        try:
            fake=SimpleNamespace(inputs=torch.empty(1,1500),request=SimpleNamespace(max_tokens=512))
            self.assertLessEqual(attention_footprint([fake]*16),32768)
            self.assertGreater(attention_footprint([fake]*17),32768)
            report['attention_workspace_guard']='passed'
            solo=[]
            for prompt in PROMPTS:
                solo.append(await finish(s.submit(GenerateRequest(prompt=prompt,max_tokens=48))))
            no_leaks()
            jobs=[s.submit(GenerateRequest(prompt=p,max_tokens=48)) for p in PROMPTS]
            together=await asyncio.gather(*(finish(j) for j in jobs))
            for i,(a,b) in enumerate(zip(solo,together)):
                if a!=b:report['mismatches'].append({'index':i,'alone':a,'batched':b})
            report['solo']=solo;report['batched']=together
            report['observed_batch']=s.engine.max_active
            self.assertGreaterEqual(s.engine.max_active,8)
            no_leaks()
            # Forced preemption copies exact KV to RAM, requeues, restores it,
            # and must not duplicate or alter any previously emitted token.
            request=GenerateRequest(prompt='Write a numbered list of 100 useful facts about radio communication. Keep going until the list is complete.',max_tokens=64)
            baseline=await finish(s.submit(request))
            self.assertEqual(len(baseline['ids']),64,'Pressure fixture must actually generate 64 tokens')
            job=s.submit(request)
            for _ in range(8):await asyncio.wait_for(job.events.get(),10)
            preserved=list(job.ids)
            job.force_preempt=True
            resumed=await finish(job)
            self.assertGreater(job.preemptions,0)
            self.assertEqual(baseline,resumed)
            self.assertEqual(job.ids[:len(preserved)],preserved)
            events=[]
            while not job.events.empty():events.append(job.events.get_nowait())
            self.assertEqual(sum(e['type']=='token' for e in events)+8,len(job.ids))
            report['forced_preemption']={'status':'passed','preemptions':job.preemptions,'output_tokens':len(job.ids)}
            no_leaks()
            # Make only 12 physical blocks available. Each request fits alone;
            # both cannot grow to their output limits at the same time.
            lease=SimpleNamespace(id='test-held-blocks',blocks=[])
            self.assertTrue(s.engine.pool.ensure(lease,(s.num_blocks-12)*16))
            old_reserve=s.reserve;s.reserve=1
            before=s.preemptions
            pressure=[s.submit(request) for _ in range(2)]
            pressured=await asyncio.gather(*(finish(j) for j in pressure))
            s.reserve=old_reserve
            s.engine.pool.release(lease)
            self.assertGreater(s.preemptions,before)
            self.assertEqual(pressure[0].preemptions,0,'Oldest request should be protected')
            self.assertGreater(pressure[1].preemptions,0,'Youngest must be preempted')
            for r in pressured:self.assertEqual(baseline,r)
            report['pressure_preemption']={'status':'passed','events':s.preemptions-before,
                                           'oldest_preemptions':pressure[0].preemptions,'youngest_preemptions':pressure[1].preemptions}
            no_leaks()
            # Completion, active cancellation, queued cancellation and swapped
            # cancellation must all return their blocks.
            jobs=[s.submit(GenerateRequest(prompt='Write 100 facts about radio.',max_tokens=128)) for _ in range(4)]
            await jobs[0].events.get()
            for j in jobs:s.cancel(j)
            for _ in range(200):
                if all(j.result.done() for j in jobs):break
                await asyncio.sleep(.01)
            self.assertTrue(all(j.result.cancelled() for j in jobs))
            no_leaks()
            older=s.submit(request);younger=s.submit(request)
            while len(younger.ids)<4:await asyncio.sleep(.01)
            younger.force_preempt=True
            while not younger.preemptions:await asyncio.sleep(.01)
            s.cancel(younger)
            await finish(older)
            for _ in range(100):
                if younger.result.done():break
                await asyncio.sleep(.01)
            self.assertTrue(younger.result.cancelled())
            no_leaks()
            # Inject one decode-workspace OOM to exercise the same youngest
            # preemption path without risking the desktop's VRAM allocation.
            original_decode=s.engine.decode
            injected={'done':False}
            def fail_once(batch):
                if len(batch)>1 and not injected['done']:
                    injected['done']=True
                    raise torch.cuda.OutOfMemoryError('injected decode OOM')
                return original_decode(batch)
            s.engine.decode=fail_once
            pair=[s.submit(request) for _ in range(2)]
            recovered=await asyncio.gather(*(finish(j) for j in pair))
            s.engine.decode=original_decode
            self.assertTrue(injected['done'])
            self.assertEqual(pair[0].preemptions,0)
            self.assertGreater(pair[1].preemptions,0)
            for out in recovered:self.assertEqual(out,baseline)
            report['cuda_oom_recovery']='passed (one injected OOM)'
            no_leaks()
            report['no_block_leak']={'status':'passed','free_blocks':len(s.engine.pool.free),'total_blocks':s.num_blocks}
            report['stats']=s.stats()
            # Record every mismatch instead of normalizing text or reusing solo outputs.
            self.assertEqual(report['mismatches'],[],json.dumps(report['mismatches'],ensure_ascii=False))
            report['status']='passed'
        except BaseException as exc:
            report['status']='failed';report['error']=str(exc)
            raise
        finally:
            await s.close()
            report['free_after_shutdown']=len(s.engine.pool.free)
            Path('tests/paged_result.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
            print(json.dumps({k:report[k] for k in ['status','mismatches','free_after_shutdown']},ensure_ascii=False),flush=True)


if __name__=='__main__':unittest.main(verbosity=2)
