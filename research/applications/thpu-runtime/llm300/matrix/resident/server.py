"""Loopback-only web application supervising one persistent ThPU model worker."""
import argparse, copy, json, os, re, secrets, signal, subprocess, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent.parent))
from locking import acquire, atomic_json
from compute_lease import acquire_compute
from run import verify, digest

class Resident:
    def __init__(self,config):
        self.config=config;self.lock=threading.RLock();self.stop=threading.Event()
        self.csrf=secrets.token_hex(32);self.process=None;self.jobs={};self.active=None;self.compute_lease=None
        self.directory=Path(config['state']);self.directory.mkdir(parents=True,exist_ok=True)
        self.state={'application':'thpu-resident-v1','state':'starting','started':time.time(),'server_pid':os.getpid(),
                    'model':'Grok-1 314B · IQ2_XXS','tiles':8,'workers':3,'cache_limit_mib':512,
                    'expert_layers':1,'context_tokens':1024,'max_reply_tokens':128,
                    'backend':'CPU-emulated ThPU','mapping':'SSD demand paging; model stays open',
                    'restart_count':0,'load_count':0}
    def save(self):
        atomic_json(self.directory/'status.json',{**self.state,'heartbeat':time.time(),'active':self.active})
    def recover_receipts(self):
        # Call only after acquiring service.lock. Never leave an interrupted job
        # claiming it is still running after a service restart.
        paths=sorted((p for p in self.directory.glob('*.json') if re.fullmatch('[0-9a-f]{32}\\.json',p.name)),key=lambda p:p.stat().st_mtime)
        for path in paths:
            job=json.loads(path.read_text(encoding='utf-8'))
            if job.get('state') in {'running','cancelling'}:
                job.update(state='failed',error='Service restarted before this request completed',finished=time.time());self._persist(job)
            self.jobs[job['id']]=job
            while len(self.jobs)>32:self.jobs.pop(next(iter(self.jobs)))
    def snapshot(self):
        with self.lock:
            s=copy.deepcopy(self.state);s.update(active=self.active,csrf=self.csrf)
            s['job']=copy.deepcopy(self.jobs.get(self.active))
            supervisor=Path(self.config.get('supervisor_state','/nonexistent'))
            try:
                v=json.loads(supervisor.read_text());s['startup_enabled']=v['startup_enabled']
                s['supervisor_heartbeat']=v['heartbeat']
            except (OSError,ValueError,KeyError):s['startup_enabled']=False
            if self.process and self.process.poll() is None:
                try:
                    for line in Path(f'/proc/{self.process.pid}/status').read_text().splitlines():
                        if line.startswith('VmRSS:'):s['rss_mib']=int(line.split()[1])/1024
                except OSError:pass
            return s
    def submit(self,prompt,limit):
        if not isinstance(prompt,str) or not prompt.strip() or len(prompt.encode('utf-8'))>4096 or '\0' in prompt:
            raise ValueError('Enter a prompt of at most 4096 UTF-8 bytes')
        if type(limit) is not int or not 1<=limit<=128:raise ValueError('Reply limit must be 1–128 tokens')
        with self.lock:
            if self.state['state']!='ready' or self.active:raise RuntimeError('The model is loading or already working')
            if not self.process or self.process.poll() is not None:raise RuntimeError('The model worker is restarting')
            self.compute_lease=acquire_compute(self.config.get('compute_lock'))
            ident=uuid.uuid4().hex
            job={'id':ident,'state':'running','prompt':prompt,'text':'','created':time.time(),'events':[],
                 'max_tokens':limit,'worker_pid':self.process.pid,'worker_session':self.state['worker_session']}
            self.jobs[ident]=job;self.active=ident;self.state['state']='generating'
            self._persist(job)
            try:self.process.stdin.write(f'{ident} {limit} {prompt.encode().hex()}\n');self.process.stdin.flush()
            except (BrokenPipeError,OSError) as e:
                job.update(state='failed',error=str(e));self._persist(job);self.active=None;self.state['state']='restarting';self.release_compute()
                raise RuntimeError('Worker disconnected; restarting') from e
            while len(self.jobs)>32:self.jobs.pop(next(iter(self.jobs)))
            self.save();return copy.deepcopy(job)
    def _persist(self,job):atomic_json(self.directory/(job['id']+'.json'),job)
    def release_compute(self):
        if self.compute_lease:self.compute_lease.close();self.compute_lease=None
    def cancel(self):
        with self.lock:
            if self.active and self.process and self.process.poll() is None:
                # Cancellation is polled at graph boundaries; it does not unload the model.
                self.jobs[self.active]['state']='cancelling';os.kill(self.process.pid,signal.SIGUSR1)
    def event(self,event):
        with self.lock:
            kind=event['type']
            if kind=='loading':self.state.update(state='loading',progress=event['percent'])
            elif kind=='ready':
                self.state.update(state='ready',worker_pid=event['pid'],loaded_at=time.time(),load_ns=event['load_ns'],
                                  parameters=event['parameters'],tiles=event.get('matrix_tiles',8),workers=event.get('workers',3),load_count=self.state['load_count']+1)
            else:
                ident=event.get('id');job=self.jobs.get(ident)
                if not job or ident!=self.active:raise ValueError('Worker response does not match active request')
                job['events'].append(event)
                if kind=='started':job['prompt_tokens']=event['prompt_tokens']
                elif kind=='token':
                    raw=b''.join(bytes.fromhex(e['hex']) for e in job['events'] if e['type']=='token')
                    job['text']=raw.decode('utf-8',errors='replace')
                    self.state['cache_bytes']=event['cache_bytes']
                elif kind in {'done','error'}:
                    job.update(state='completed' if kind=='done' else 'failed',finished=time.time())
                    if kind=='error':job['error']=bytes.fromhex(event['hex']).decode('utf-8',errors='replace')
                    else:job.update(reason=event['reason'],elapsed_ns=event['elapsed_ns'],tokens=event['tokens'])
                    self.active=None;self.state['state']='ready';self.state['last_job']=ident;self.release_compute()
                self._persist(job)
            self.save()
    def supervise(self):
        model_lock=None
        try:
            runtime=Path(self.config['runtime']);model_dir=Path(self.config['model'])
            model_lock=acquire(model_dir/'model-run.lock')
            self.state['state']='verifying';self.save()
            build=json.loads((runtime/'build.json').read_text())
            if os.environ.get('THPU_FABRIC')=='180' and not build.get('fabric180_sha256'):
                raise ValueError('Fabric180 requires a source-built resident worker with fabric180_sha256 in build.json')
            for name,sha in build['files'].items():
                if digest(runtime/name)!=sha:raise ValueError('Runtime checksum mismatch: '+name)
            model,_=verify(model_dir,True,True)
            env=dict(os.environ,LD_LIBRARY_PATH=str(runtime/'lib'),LD_PRELOAD=str(runtime/'lib/libthpu_demand_mmap.so'))
            for key in ('THPU_TEST_ZERO_TILE','THPU_MATRIX_AUDIT','THPU_MATRIX_AUDIT_STOP'):env.pop(key,None)
            while not self.stop.is_set():
                session=uuid.uuid4().hex;folder=self.directory/session;folder.mkdir()
                with self.lock:
                    self.state.update(state='loading',progress=0,worker_session=session,worker_pid=None,loaded_at=None,cache_bytes=0);self.save()
                with (folder/'worker.log').open('a') as log:
                    child=subprocess.Popen([str(runtime/'resident-worker'),str(model)],cwd=folder,env=env,
                        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
                    with self.lock:self.process=child
                    try:
                        for line in child.stdout:
                            event=json.loads(line)
                            with (folder/'events.jsonl').open('a') as f:f.write(line)
                            self.event(event)
                    finally:
                        if child.poll() is None:child.terminate()
                        try:child.wait(timeout=10)
                        except subprocess.TimeoutExpired:child.kill();child.wait()
                with self.lock:
                    if self.active:
                        job=self.jobs[self.active];job.update(state='failed',error=f'Model worker exited ({child.returncode})',finished=time.time());self._persist(job);self.active=None
                    self.process=None;self.release_compute()
                    self.state.update(state='stopped' if self.stop.is_set() else 'restarting',last_exit=child.returncode)
                    self.state['restart_count']+=not self.stop.is_set();self.save()
                if self.stop.wait(min(60,5*max(1,self.state['restart_count']))):break
        except Exception as e:
            with self.lock:self.state.update(state='failed',error=str(e));self.save()
        finally:
            self.release_compute()
            if model_lock:model_lock.close()
    def close(self):
        self.stop.set()
        with self.lock:
            if self.process and self.process.poll() is None:self.process.terminate()

class Handler(BaseHTTPRequestHandler):
    server_version='ThPU/1'
    def log_message(self,*args):pass
    def send(self,status,body,kind='application/json'):
        data=json.dumps(body).encode() if kind=='application/json' else body
        self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        try:self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):pass
    def valid_host(self):
        return self.headers.get('Host') in {f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}
    def do_GET(self):
        if not self.valid_host():return self.send(403,{'error':'Local access only'})
        path=self.path.split('?',1)[0];app=self.server.app
        if path=='/api/status':return self.send(200,app.snapshot())
        if path.startswith('/api/jobs/'):
            with app.lock:job=copy.deepcopy(app.jobs.get(path.rsplit('/',1)[-1]))
            return self.send(200 if job else 404,job or {'error':'Request is no longer in memory; its receipt is on disk'})
        files={'/':('index.html','text/html; charset=utf-8'),'/app.js':('app.js','text/javascript; charset=utf-8'),'/style.css':('style.css','text/css; charset=utf-8')}
        if path in files:
            name,kind=files[path];return self.send(200,(ROOT/name).read_bytes(),kind)
        self.send(404,{'error':'Not found'})
    def do_POST(self):
        app=self.server.app
        if not self.valid_host():return self.send(403,{'error':'Local access only'})
        origin=self.headers.get('Origin')
        if origin and origin not in {f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'}:
            return self.send(403,{'error':'Origin rejected'})
        if not secrets.compare_digest(self.headers.get('X-ThPU-Token',''),app.csrf):return self.send(403,{'error':'Refresh this page before sending'})
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<=size<=32768:return self.send(413,{'error':'Request too large'})
            if self.headers.get('Content-Type','').split(';')[0]!='application/json':return self.send(415,{'error':'JSON required'})
            data=json.loads(self.rfile.read(size) or b'{}')
            if not isinstance(data,dict):raise ValueError('Expected an object')
            if self.path=='/api/generate':return self.send(202,app.submit(data.get('prompt'),data.get('max_tokens',16)))
            if self.path=='/api/cancel':app.cancel();return self.send(200,{'state':'cancelling'})
            if self.path=='/api/shutdown':
                self.send(200,{'state':'stopping'});app.close();threading.Thread(target=self.server.shutdown,daemon=True).start();return
            self.send(404,{'error':'Not found'})
        except (ValueError,UnicodeError) as e:self.send(400,{'error':str(e)})
        except RuntimeError as e:self.send(409,{'error':str(e)})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);args=ap.parse_args()
    config=json.loads(args.config.read_text(encoding='utf-8-sig'));app=Resident(config)
    service_lock=acquire(app.directory/'service.lock')
    app.recover_receipts()
    http=ThreadingHTTPServer(('127.0.0.1',config.get('port',8741)),Handler);http.app=app
    worker=threading.Thread(target=app.supervise,daemon=True);worker.start()
    def heartbeat():
        while not app.stop.wait(3):
            with app.lock:app.save()
    threading.Thread(target=heartbeat,daemon=True).start()
    try:http.serve_forever(poll_interval=.5)
    finally:app.close();worker.join(15);http.server_close();service_lock.close()
if __name__=='__main__':main()
