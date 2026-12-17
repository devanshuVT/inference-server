import argparse,json,time,urllib.request,sys,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bench import summary
from vram import VRAMMonitor
ROOT=Path(__file__).resolve().parent
BASE='http://127.0.0.1:8000'
MODEL=os.environ.get('MODEL_ID','Qwen/Qwen2.5-1.5B-Instruct')
PROMPTS=['Context: Radio signals carry information over the air. '*r+'Write a numbered list of 100 useful facts about radio communication. Keep going until the list is complete.' for r in [0,12,60]]
def api(route,data=None):
    req=urllib.request.Request(BASE+route,data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=180) as r:
        body=r.read();return json.loads(body) if body else {}
def request(backend,index,max_tokens=64):
    p=PROMPTS[index%3];payload={'max_tokens':max_tokens,'temperature':0.0,'stream':True}
    if backend=='custom':payload['prompt']=p;route='/generate'
    else:
        payload.update(model=MODEL,messages=[{'role':'user','content':p}],stream_options={'include_usage':True},return_token_ids=True,repetition_penalty=1.0,top_p=1.0,top_k=-1,seed=0,ignore_eos=False,stop_token_ids=[151645,151643]);route='/v1/chat/completions'
    started=time.perf_counter();first=None;times=[];ids=[];text='';usage=None;prompt_ids=None;done=False
    req=urllib.request.Request(BASE+route,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=180) as r:
            for line in r:
                if not line.startswith(b'data: '):continue
                data=line[6:].strip()
                if data==b'[DONE]':done=True;break
                e=json.loads(data);now=time.perf_counter()-started
                if e.get('type')=='error' or 'error' in e:raise RuntimeError(e)
                if backend=='custom':
                    token=e.get('type')=='token';delta=e.get('text','') if token else '';new=[e['token_id']] if token else []
                else:
                    choices=e.get('choices',[]);c=choices[0] if choices else {};delta=c.get('delta',{}).get('content') or '';new=c.get('token_ids') or []
                    prompt_ids=e.get('prompt_token_ids') or c.get('prompt_token_ids') or prompt_ids
                if new:times.append({'time_s':now,'tokens':len(new)})
                if delta and first is None:first=now
                ids+=new;text+=delta
                if e.get('usage'):usage=e['usage']
        if not done or usage is None:raise RuntimeError('Incomplete SSE')
        return {'index':index,'prompt_group':index%3,'latency_s':time.perf_counter()-started,'ttft_s':first,'completion_tokens':usage['completion_tokens'],'prompt_tokens':usage['prompt_tokens'],'token_ids':ids,'prompt_token_ids':prompt_ids,'text':text,'token_arrivals':times,'error':None}
    except Exception as e:return {'index':index,'error':repr(e),'latency_s':time.perf_counter()-started}
def main():
    a=argparse.ArgumentParser();a.add_argument('--backend',required=True,choices=['custom','vllm']);a.add_argument('--label',required=True);a.add_argument('--concurrency',type=int,nargs='+',default=[16]);a.add_argument('--repeats',type=int,default=3);a.add_argument('--warmup-requests',type=int,default=0);args=a.parse_args()
    path=ROOT/(args.label+'.json');result={'backend':args.backend,'label':args.label,'runs':[],'prompts':PROMPTS,'max_tokens':64,'temperature':0,'method':'Historical HTTP SSE workload, with native output token IDs returned for audit; 60 requests per repeat, closed loop, client first submit to final completion. TTFT first nonempty text.','status':'running','profiled':False}
    def save():path.write_text(json.dumps(result,indent=2)+'\n')
    if path.exists():raise SystemExit(f'Refusing to overwrite {path}; choose a new --label')
    save()
    for c in args.concurrency:
        with ThreadPoolExecutor(max_workers=c) as pool:
            warm=[pool.submit(request,args.backend,i) for i in range(max(3,c,args.warmup_requests))]
            warm=[f.result() for f in warm];result['warmup_errors']=[x for x in warm if x['error']];save()
            if result['warmup_errors']:raise RuntimeError(result['warmup_errors'])
            for repeat in range(args.repeats):
                before=api('/health');monitor=VRAMMonitor().start();epoch_start=time.time();started=time.perf_counter()
                futures=[pool.submit(request,args.backend,i,64) for i in range(60)]
                rows=[f.result() for f in as_completed(futures)];elapsed=time.perf_counter()-started;vram=monitor.stop();after=api('/health');good=[r for r in rows if not r['error']]
                run={'epoch_start':epoch_start,'epoch_end':time.time(),'warmup_requests':max(3,c,args.warmup_requests),'concurrency':c,'repeat':repeat,'overall':summary(good,elapsed) if good else {},'failures':len(rows)-len(good),'samples':sorted(rows,key=lambda x:x['index']),'before':before,'after':after,'vram':vram}
                result['runs'].append(run);save();print(json.dumps({'label':args.label,'c':c,'repeat':repeat,'failures':run['failures'],**run['overall']}),flush=True)
    result['status']='completed';save()
if __name__=='__main__':main()
