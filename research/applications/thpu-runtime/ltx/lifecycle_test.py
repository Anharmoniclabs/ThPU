"""Opt-in cancellation/recovery checks against an idle, owned local video service."""
import argparse,json,os,signal,time,urllib.request
from pathlib import Path
BASE='http://127.0.0.1:8742'
def get(path):
    with urllib.request.urlopen(BASE+path,timeout=4) as response:return json.load(response)
def post(path,data):
    state=get('/api/status');request=urllib.request.Request(BASE+path,data=json.dumps(data).encode(),headers={'Content-Type':'application/json','X-ThPU-Token':state['csrf']})
    with urllib.request.urlopen(request,timeout=5) as response:return json.load(response)
def safe(state):return {k:v for k,v in state.items() if k not in {'csrf','jobs'}}
def wait(predicate,seconds=180):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        try:
            state=get('/api/status')
            if predicate(state):return state
        except OSError:pass
        time.sleep(1)
    raise TimeoutError('Video service did not reach the expected state')
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--cancel',action='store_true');p.add_argument('--recover',action='store_true');a=p.parse_args()
    state=get('/api/status');assert state['application']=='thpu-ltx-v1' and state['state']=='ready' and not state['active'];report={'initial':safe(state)}
    if a.cancel:
        # Same known validation prompt allows reuse of the resident prompt cache.
        job=post('/api/generate',{'prompt':'A tiny red robot walks across a wooden desk. The camera slowly moves closer, soft morning light, detailed cinematic stop-motion style.','width':256,'height':256,'frames':17,'seed':43})
        post('/api/cancel',{});after=wait(lambda s:not s['active'] and s['state']=='ready',900)
        job=get('/api/jobs/'+job['id']);assert job['state']=='cancelled',job
        assert after['worker_pid']==state['worker_pid'];report.update(cancellation=job,after_cancel=safe(after))
    if a.recover:
        state=get('/api/status');assert state['state']=='ready' and not state['active']
        worker=Path('/proc')/str(state['worker_pid']);assert worker.joinpath('exe').resolve().name=='thpu-ltx-worker'
        os.kill(state['worker_pid'],signal.SIGTERM)
        recovered=wait(lambda s:s['state']=='ready' and s['worker_pid']!=state['worker_pid']);report['worker_recovery']=safe(recovered)
        server=Path('/proc')/str(recovered['server_pid']);command=server.joinpath('cmdline').read_bytes()
        assert b'/ltx/server.py\0' in command and b'--config\0' in command
        os.kill(recovered['server_pid'],signal.SIGTERM)
        final=wait(lambda s:s['state']=='ready' and s.get('server_pid')!=recovered['server_pid']);report['service_recovery']=safe(final)
        assert not Path('/proc',str(recovered['worker_pid'])).exists(),'Orphan worker survived service exit'
        report['orphan_worker_terminated']=True
    a.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print('PASS: requested video lifecycle checks',flush=True)
if __name__=='__main__':main()
