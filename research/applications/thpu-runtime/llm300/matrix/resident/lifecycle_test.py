"""Opt-in WSL integration test of cancellation and owned-process crash recovery.

Runs one real token, then deliberately terminates this app's idle native worker
and its web service. Use only while the Windows sign-in supervisor is running.
"""
import argparse, hashlib, json, os, signal, time, urllib.request
from pathlib import Path
BASE='http://127.0.0.1:8741'
def get(path='/api/status'):
    with urllib.request.urlopen(BASE+path,timeout=4) as r:return json.load(r)
def post(path,data=None):
    state=get();r=urllib.request.Request(BASE+path,data=json.dumps(data or {}).encode(),
        headers={'Content-Type':'application/json','X-ThPU-Token':state['csrf']})
    with urllib.request.urlopen(r,timeout=5) as response:return json.load(response)
def wait(predicate,seconds=180):
    until=time.monotonic()+seconds
    while time.monotonic()<until:
        try:
            value=predicate()
            if value:return value
        except (OSError,ValueError):pass
        time.sleep(1)
    raise TimeoutError('Expected lifecycle transition did not complete')
def done(ident):
    job=get('/api/jobs/'+ident);return job if job['state'] in {'completed','failed'} else None
def ready():
    s=get();return s if s['state']=='ready' else None
def public(s):return {k:v for k,v in s.items() if k not in {'csrf','job'}}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    config=json.loads(a.config.read_text());a.out.mkdir(parents=True,exist_ok=False)
    state=wait(ready);report={'initial':public(state)};original=state['worker_pid']
    assert Path(f'/proc/{original}/exe').resolve()==Path(config['runtime'])/'resident-worker'
    invalid=post('/api/generate',{'prompt':'a '*1000,'max_tokens':128});invalid=wait(lambda:done(invalid['id']))
    assert invalid['state']=='failed' and 'context' in invalid['error']
    assert get()['worker_pid']==original;report['context_rejection']=invalid
    job=post('/api/generate',{'prompt':'Hello','max_tokens':128})
    wait(lambda:any(e['type']=='started' for e in get('/api/jobs/'+job['id'])['events']))
    post('/api/cancel');cancelled=wait(lambda:done(job['id']))
    assert cancelled['state']=='completed' and cancelled['reason']=='cancelled'
    assert get()['worker_pid']==original;report['cancellation']=cancelled
    job=post('/api/generate',{'prompt':'Hello','max_tokens':1});print('VERIFYING TOKEN '+job['id'],flush=True)
    good=wait(lambda:done(job['id']),2400)
    assert good['state']=='completed' and good['text']==' World'
    assert get()['worker_pid']==original;report['after_cancel_request']=good
    scores=Path(config['state'])/state['worker_session']/(job['id']+'.f32')
    data=scores.read_bytes();assert len(data)==131072*4
    assert hashlib.sha256(data).hexdigest()=='b5fb18d1dcea3850f3ef43cead8755825c19913390539a6942f7a7584602c62e'
    (a.out/'scores.f32').write_bytes(data)
    # Deliberately terminate only the verified, idle, owned worker.
    os.kill(original,signal.SIGTERM)
    def new_worker():
        s=ready();return s if s and s['worker_pid']!=original else None
    recovered=wait(new_worker)
    assert recovered['load_count']==state['load_count']+1
    report['worker_recovery']=public(recovered);print('WORKER RECOVERED',flush=True)
    server_pid=recovered['server_pid'];child_pid=recovered['worker_pid']
    cmd=Path(f'/proc/{server_pid}/cmdline').read_bytes().split(b'\0')
    assert str(Path(__file__).with_name('server.py')).encode() in cmd
    assert int(next(x.split(':')[1] for x in Path(f'/proc/{child_pid}/status').read_text().splitlines() if x.startswith('PPid:')))==server_pid
    os.kill(server_pid,signal.SIGKILL)
    def new_server():
        s=ready();return s if s and s['server_pid']!=server_pid else None
    recovered=wait(new_server)
    old_exe=Path(f'/proc/{child_pid}/exe')
    assert not old_exe.exists(),'Old worker still running after service death'
    report['service_recovery']=public(recovered);report['orphan_worker_terminated']=True
    (a.out/'lifecycle.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: context rejection, cancellation, post-cancel exact token, worker restart, service restart and no orphan',flush=True)
if __name__=='__main__':main()
