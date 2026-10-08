"""Capacity sweep; workload-defined active capacity, not a universal batch limit."""
import asyncio,json,time
from pathlib import Path
from server.main import GenerateRequest
from server.paged_scheduler import Scheduler
from bench.vram import VRAMMonitor

PROMPT='Write a numbered list of 100 useful facts about radio communication. Keep going until the list is complete.'
async def main():
    s=Scheduler(max_batch_size=256,num_blocks=1024)
    s.max_queue=512
    await s.start()
    records=[]
    try:
        for batch in [16,32,64,128,256]:
            s.engine.max_active=0;s.engine.pool.peak_used=0
            previous=s.preemptions;started=time.perf_counter()
            monitor=VRAMMonitor().start()
            jobs=[s.submit(GenerateRequest(prompt=PROMPT,max_tokens=64)) for _ in range(batch)]
            try:
                out=await asyncio.wait_for(asyncio.gather(*(j.result for j in jobs)),240)
                record={'requested_batch':batch,'status':'passed','observed_max_active':s.engine.max_active,
                        'output_tokens':sum(len(j.ids) for j in jobs),'prompt_tokens':jobs[0].inputs.shape[1],
                        'elapsed_s':time.perf_counter()-started,'preemptions':s.preemptions-previous,
                        'free_blocks_after':len(s.engine.pool.free),'peak_blocks':s.engine.pool.peak_used,
                        'pytorch_peak_allocated_bytes':s.stats()['peak_allocated_bytes'],
                        'pytorch_peak_reserved_bytes':s.stats()['peak_reserved_bytes']}
                s.engine.pool.check([])
            except Exception as exc:
                record={'requested_batch':batch,'status':'failed','error':str(exc),'observed_max_active':s.engine.max_active}
            finally:
                record['vram']=monitor.stop()
            records.append(record)
            Path('bench/capacity_paged.json').write_text(json.dumps(records,indent=2)+'\n')
            print(json.dumps(record),flush=True)
            if record['status']=='failed':break
    finally:await s.close()

if __name__=='__main__':asyncio.run(main())
