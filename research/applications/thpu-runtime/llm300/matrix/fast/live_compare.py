"""Authorized resident-model A/B test, preserving private conversation receipts.

Restarts only this application's service through its API. Four fresh workers
run the same two-token prompt in reference/compact/compact/reference order.
Weights and OS caches are not flushed. No full native-CPU baseline is run.
"""
import argparse,hashlib,json,time,urllib.request
from pathlib import Path
BASE='http://127.0.0.1:8741'
def get(path='/api/status'):
    with urllib.request.urlopen(BASE+path,timeout=5) as r:return json.load(r)
def post(path,data=None):
    status=get();request=urllib.request.Request(BASE+path,data=json.dumps(data or {}).encode(),
        headers={'Content-Type':'application/json','X-ThPU-Token':status['csrf']})
    with urllib.request.urlopen(request,timeout=8) as r:return json.load(r)
def wait(predicate,seconds=300):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        try:
            value=predicate()
            if value:return value
        except (OSError,ValueError):pass
        time.sleep(1)
    raise TimeoutError('Expected service transition did not complete')
def ready():
    state=get();return state if state['state']=='ready' and state['active'] is None else None
def public(state):return {k:v for k,v in state.items() if k not in {'csrf','job'}}
def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');temp.replace(path)
def checked(runtime):
    build=json.loads((runtime/'build.json').read_text())
    for name,sha in build['files'].items():
        if hashlib.sha256((runtime/name).read_bytes()).hexdigest()!=sha:raise ValueError('Runtime mismatch: '+name)
    return build
def switch(config_path,config,runtime):
    state=ready()
    if not state:raise RuntimeError('Cannot switch while another request is active')
    old_pid=state['worker_pid'];config['runtime']=str(runtime);write(config_path,config)
    post('/api/shutdown')
    def replacement():
        state=ready();return state if state and state['worker_pid']!=old_pid else None
    return wait(replacement)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--candidate',type=Path,required=True);ap.add_argument('--reference-scores',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    config=json.loads(args.config.read_text(encoding='utf-8-sig'));baseline=Path(config['runtime']);candidate=args.candidate.resolve()
    builds={'reference':checked(baseline),'compact':checked(candidate)}
    assert baseline!=candidate
    for name,build in builds.items():write(args.out/(name+'-build.json'),build)
    expected=args.reference_scores.read_bytes();assert len(expected)==2*131072*4
    report={'prompt':'Hello','new_tokens':2,'order':['reference','compact','compact','reference'],
            'cache_policy':'fresh native worker and packed cache each trial; shared OS/file caches not flushed',
            'full_native_cpu_baseline':False,'trials':[],'state':'preparing'}
    write(args.out/'comparison.json',report)
    state=get()
    if state['active']:
        before=len([e for e in state['job']['events'] if e['type']=='token'])
        post('/api/cancel');wait(ready)
        report['interrupted_private_reply']={'tokens_before_stop':before,'receipt_retained_locally':True}
        print('Previous reply stopped; private text retained locally',flush=True)
    for index,mode in enumerate(report['order']):
        folder=args.out/f'{index}-{mode}';folder.mkdir()
        state=switch(args.config,config,candidate if mode=='compact' else baseline)
        trial={'index':index,'mode':mode,'before':public(state),'state':'running'};report['trials'].append(trial)
        report.update(state='running',current=index);write(args.out/'comparison.json',report)
        job=post('/api/generate',{'prompt':'Hello','max_tokens':2});ident=job['id'];trial['job_id']=ident
        write(args.out/'comparison.json',report);print('RUNNING',index,mode,'worker',state['worker_pid'],flush=True)
        last_count=-1;deadline=time.monotonic()+2400
        while time.monotonic()<deadline:
            job=get('/api/jobs/'+ident)
            count=sum(e['type']=='token' for e in job['events'])
            if count!=last_count:print('PROGRESS',index,count,'tokens',flush=True);last_count=count
            if job['state'] in {'completed','failed'}:break
            time.sleep(2)
        write(folder/'job.json',job)
        if job['state']!='completed' or job.get('reason')!='limit' or job['text']!=' World!':raise RuntimeError('Generation did not match the expected completion')
        raw=Path(config['state'])/state['worker_session'];scores=(raw/(ident+'.f32')).read_bytes()
        (folder/'scores.f32').write_bytes(scores)
        if scores!=expected:raise RuntimeError('Full logits differ from the verified matrix reference')
        for filename in ('matrix.tsv','events.jsonl'):(folder/filename).write_bytes((raw/filename).read_bytes())
        events=[e for e in job['events'] if e['type']=='token']
        assert len(events)==2 and all(len(e['matrix_tiles'])==8 and min(e['matrix_tiles'])>0 for e in events)
        matrix_lines=(folder/'matrix.tsv').read_text().splitlines();keys=matrix_lines[0].split('\t')
        matrices=[dict(zip(keys,line.split('\t'))) for line in matrix_lines[1:]]
        assert len(matrices)==8
        trial.update(state='completed',seconds=job['elapsed_ns']/1e9,logits_equal=True,
            matrix_seconds=sum(int(row['elapsed_ns']) for row in matrices)/1e9,
            per_step_seconds=[e['eval_ns']/1e9 for e in events],
            matrix_qmul=sum(sum(e['matrix_tiles']) for e in events),after=public(get()))
        write(args.out/'comparison.json',report);print('COMPLETED',index,mode,trial['seconds'],'seconds',flush=True)
    # Deploy only after every completed model run has matched the saved logits.
    import statistics
    summary={}
    for mode in ('reference','compact'):
        rows=[r for r in report['trials'] if r['mode']==mode]
        summary[mode]={'seconds':statistics.median(r['seconds'] for r in rows),
                       'matrix_seconds':statistics.median(r['matrix_seconds'] for r in rows)}
    summary['observed_total_speedup']=summary['reference']['seconds']/summary['compact']['seconds']
    summary['matrix_speedup']=summary['reference']['matrix_seconds']/summary['compact']['matrix_seconds']
    selected=candidate if summary['compact']['seconds']<summary['reference']['seconds'] else baseline
    state=switch(args.config,config,selected)
    report.update(state='completed',summary=summary,deployed='compact' if selected==candidate else 'reference',final=public(state))
    write(args.out/'comparison.json',report);print(json.dumps({'summary':summary,'deployed':report['deployed']},indent=2),flush=True)
if __name__=='__main__':main()
