"""Compare decode shapes using the same M2 cache, model, prompt and GPU."""
import asyncio, json, time
from pathlib import Path
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from server.scheduler import BatchEngine, Job
from server.main import GenerateRequest, Decode

engine=BatchEngine(8,2048)
prompt='Write a numbered list of 100 useful facts about radio communication. Keep going until the list is complete.'
inputs=engine.engine.encode(prompt)
req=GenerateRequest(prompt=prompt,max_tokens=64)
loop=asyncio.new_event_loop()
job=Job(req,inputs,asyncio.Queue(),loop.create_future());job.slot=0
original=engine.cache.update
mode='full'
def update(k,v,layer_idx,cache_kwargs=None):
    engine.cache.slot_keys[layer_idx][engine.cache.rows,:,engine.cache.positions,:]=k[:,:,0,:]
    engine.cache.slot_values[layer_idx][engine.cache.rows,:,engine.cache.positions,:]=v[:,:,0,:]
    length=2048 if mode=='full' else job.length+1
    rows=8 if mode in ['full','trim_length'] else 1
    return engine.cache.slot_keys[layer_idx][:rows,:,:length,:],engine.cache.slot_values[layer_idx][:rows,:,:length,:]
engine.cache.update=update
@torch.inference_mode()
def step():
    rows=8 if mode in ['full','trim_length'] else 1
    length=2048 if mode=='full' else job.length+1
    pos=torch.tensor([job.length]+[0]*(rows-1),device=engine.device)
    engine.cache.rows=torch.arange(rows,device=engine.device);engine.cache.positions=pos
    mask=(torch.arange(length,device=engine.device)[None,:]<=pos[:,None])[:,None,None,:]
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        out=engine.model(input_ids=torch.tensor([job.ids[-1]]+[151643]*(rows-1),device=engine.device)[:,None],position_ids=pos[:,None],cache_position=torch.zeros(1,device=engine.device,dtype=torch.long),attention_mask={'full_attention':mask},past_key_values=engine.cache,use_cache=True,logits_to_keep=1)
    token=out.logits[0,-1].argmax().item()
    job.ids.append(token);job.length+=1
results={}
for mode in ['full','trim_length','active_rows_and_length','m1']:
    times=[]
    for repeat in range(3):
        if mode=='m1':d=Decode(engine.engine,req,inputs);d.step()
        else:
            job.ids=[engine.prefill(job)]
        torch.cuda.synchronize(); started=time.perf_counter()
        for _ in range(32):
            if mode=='m1':d.step()
            else:step()
        torch.cuda.synchronize();times.append((time.perf_counter()-started)/32)
    results[mode]={'step_ms':sum(times)/len(times)*1000,'repeats_s_per_step':times}
    print(mode,results[mode],flush=True)
    if mode=='active_rows_and_length':
        job.ids=[engine.prefill(job)]
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(8):step()
        Path('bench/profile_active.txt').write_text('\n'.join(line.rstrip() for line in prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=20).splitlines())+'\n')
Path('bench/profile_decode.json').write_text(json.dumps(results,indent=2)+'\n')
