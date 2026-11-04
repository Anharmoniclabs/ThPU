"""Local video studio with one persistent native LTX worker."""
import argparse,copy,hashlib,json,mimetypes,os,re,secrets,signal,subprocess,sys,threading,time,uuid
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'llm300'))
from locking import acquire,atomic_json
from compute_lease import acquire_compute

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def validate(data):
    prompt=data.get('prompt');w=data.get('width',256);h=data.get('height',256);frames=data.get('frames',17);seed=data.get('seed',42)
    if not isinstance(prompt,str) or not prompt.strip() or len(prompt.encode('utf-8'))>4096 or '\0' in prompt:raise ValueError('Enter a prompt of at most 4096 UTF-8 bytes.')
    if any(type(n) is not int for n in (w,h,frames,seed)):raise ValueError('Size, frame count and seed must be integers.')
    if min(w,h)<128 or max(w,h)>768 or w%64 or h%64:raise ValueError('Use dimensions divisible by 64, from 128 to 768.')
    if frames<9 or frames>97 or (frames-1)%8:raise ValueError('Use 9, 17, 25, 33, 49, 65 or 97 frames.')
    if w*h*((frames-1)//8+1)>512*512*5:raise ValueError('Use fewer frames or a smaller size for this PC.')
    if not 0<=seed<2**31:raise ValueError('Seed must be from 0 to 2147483647.')
    return {'prompt':prompt,'width':w,'height':h,'frames':frames,'seed':seed}

class Video:
    def __init__(self,config):
        self.config=config;self.directory=Path(config['state']);self.directory.mkdir(parents=True,exist_ok=True)
        self.lock=threading.RLock();self.stop=threading.Event();self.process=None;self.active=None;self.lease=None
        self.csrf=secrets.token_hex(32);self.jobs={}
        self.state={'application':'thpu-ltx-v1','server_pid':os.getpid(),'state':'starting','model':'LTX-2.3 22B Distilled','text_encoder':'Gemma 3 12B QAT','steps':8,'fps':24,'tiles':8,'workers':3,'load_count':0,'restart_count':0,'started':time.time()}
        for p in sorted(self.directory.glob('*.json'),key=lambda p:p.stat().st_mtime)[-40:]:
            if not re.fullmatch(r'[0-9a-f]{32}\.json',p.name):continue
            job=json.loads(p.read_text(encoding='utf-8'))
            if job['state'] in {'running','encoding','cancelling'}:job.update(state='failed',error='Video service restarted before completion.');atomic_json(p,job)
            self.jobs[job['id']]=job
    def persist(self,job):atomic_json(self.directory/(job['id']+'.json'),job)
    def release(self):
        if self.lease:self.lease.close();self.lease=None
    def snapshot(self):
        with self.lock:
            result=copy.deepcopy(self.state);result.update(active=self.active,csrf=self.csrf,jobs=list(copy.deepcopy(self.jobs).values())[-20:])
            result['startup_enabled']=False
            try:result['startup_enabled']=json.loads(Path(self.config['supervisor_state']).read_text())['startup_enabled']
            except (OSError,KeyError,ValueError):pass
            return result
    def submit(self,data):
        data=validate(data)
        with self.lock:
            if self.active or self.state['state']!='ready':raise RuntimeError('The video model is loading or already working.')
            if not self.process or self.process.poll() is not None:raise RuntimeError('The video worker is restarting.')
            lease=acquire_compute(self.config.get('compute_lock'))
            ident=uuid.uuid4().hex;job={'id':ident,**data,'state':'running','created':time.time(),'events':[],'worker_pid':self.process.pid}
            self.lease=lease;self.jobs[ident]=job;self.active=ident;self.state['state']='generating';self.persist(job)
            try:self.process.stdin.write(json.dumps({'id':ident,**data})+'\n');self.process.stdin.flush()
            except (OSError,BrokenPipeError):self.release();self.active=None;self.state['state']='restarting';job.update(state='failed',error='Worker disconnected.');self.persist(job);raise RuntimeError('Worker disconnected; restarting.') from None
            return copy.deepcopy(job)
    def cancel(self):
        with self.lock:
            if self.active and self.process and self.process.poll() is None:
                self.jobs[self.active]['state']='cancelling';self.persist(self.jobs[self.active]);os.kill(self.process.pid,signal.SIGUSR1)
    def encode(self,job,event):
        folder=self.directory/job['id'];command=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f"{event['width']}x{event['height']}",'-r',str(event['fps']),'-i',str(folder/'frames.rgb')]
        if event.get('audio'):
            audio=event['audio'];command+=['-f','f32le','-ar',str(audio['sample_rate']),'-ac',str(audio['channels']),'-i',str(folder/'audio.f32')]
        command+=['-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart']
        if event.get('audio'):command+=['-c:a','aac','-af','apad','-shortest']
        subprocess.run(command+[str(folder/'video.mp4')],check=True,timeout=180)
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(folder/'video.mp4'),'-frames:v','1',str(folder/'poster.png')],check=True,timeout=60)
        video=folder/'video.mp4';job.update(state='completed',finished=time.time(),video=f"/media/{job['id']}/video.mp4",poster=f"/media/{job['id']}/poster.png",video_sha256=digest(video),native=event)
    def event(self,event):
        kind=event.get('type')
        with self.lock:
            if kind=='loading':self.state['state']='loading';return
            if kind=='ready':
                self.state.update(state='ready', worker_pid=event['pid'], load_count=self.state['load_count']+1,
                                  load_seconds=event['load_seconds'], tiles=event.get('tiles',8), workers=event.get('workers',3))
                return
            if kind=='fatal':raise RuntimeError(event['error'])
            ident=event.get('id')
            if not ident or ident!=self.active:raise ValueError('Video event does not match the active request.')
            job=self.jobs[ident];job['events'].append(event)
            if kind=='progress':job['progress']={k:event[k] for k in ('step','steps','step_seconds')}
            if kind=='error':
                job.update(state='cancelled' if job['state']=='cancelling' else 'failed',error=event['error'],finished=time.time());self.active=None;self.state['state']='ready';self.release()
            if kind=='done':job['state']='encoding';self.state['state']='encoding'
            self.persist(job)
        if kind=='done':
            try:self.encode(job,event)
            except (OSError,subprocess.SubprocessError,ValueError) as error:job.update(state='failed',error=str(error),finished=time.time())
            with self.lock:self.persist(job);self.active=None;self.state['state']='ready';self.release()
    def verify(self):
        runtime=Path(self.config['runtime']);build=json.loads((runtime.parent/'build.json').read_text())
        for name,sha in build['files'].items():
            if digest(runtime/name)!=sha:raise ValueError('Runtime checksum mismatch: '+name)
        model=Path(self.config['model']);manifest=json.loads((ROOT/'models.json').read_text())
        receipt=json.loads((model/'verified-models.json').read_text())
        for item in manifest['files']:
            path=model/Path(item['file']).name;stat=path.stat();old=receipt['files'][item['role']]
            if stat.st_size!=item['bytes']:raise ValueError('Model size mismatch: '+path.name)
            if old['sha256']!=item['sha256'] or old['mtime_ns']!=stat.st_mtime_ns:
                if digest(path)!=item['sha256']:raise ValueError('Model checksum mismatch: '+path.name)
    def supervise(self):
        try:
            self.state['state']='verifying';self.verify();runtime=Path(self.config['runtime'])
            env=dict(os.environ,LD_LIBRARY_PATH=str(runtime),THPU_LTX_ROUTE='1',OMP_NUM_THREADS='3')
            for key in ('LD_PRELOAD','THPU_LTX_FAULT_TILE','THPU_TEST_ZERO_TILE'):env.pop(key,None)
            while not self.stop.is_set():
                session=uuid.uuid4().hex;folder=self.directory/('worker-'+session);folder.mkdir()
                with (folder/'worker.log').open('a',encoding='utf-8') as log:
                    with self.lock:self.state.update(state='loading',worker_session=session)
                    child=subprocess.Popen([str(runtime/'thpu-ltx-worker'),self.config['model'],str(self.directory)],env=env,cwd=folder,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
                    with self.lock:self.process=child
                    try:
                        for line in child.stdout:
                            try:event=json.loads(line)
                            except ValueError:log.write(line);log.flush();continue
                            with (folder/'events.jsonl').open('a',encoding='utf-8') as out:out.write(line)
                            self.event(event)
                    finally:
                        if child.poll() is None:child.terminate()
                        try:child.wait(timeout=15)
                        except subprocess.TimeoutExpired:child.kill();child.wait()
                with self.lock:
                    if self.active:
                        job=self.jobs[self.active];job.update(state='failed',error=f'Video worker exited ({child.returncode}); see worker log.',finished=time.time());self.persist(job);self.active=None
                    self.release();self.process=None;self.state['state']='stopped' if self.stop.is_set() else 'restarting';self.state['restart_count']+=1
                if self.stop.wait(min(60,5*self.state['restart_count'])):break
        except Exception as error:
            with self.lock:self.state.update(state='failed',error=str(error));self.release()
    def close(self):
        self.stop.set()
        with self.lock:
            if self.process and self.process.poll() is None:self.process.terminate()

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def local(self):return self.headers.get('Host') in {f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}
    def send(self,code,value,kind='application/json'):
        data=json.dumps(value).encode() if kind=='application/json' else value
        self.send_response(code);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; frame-ancestors 'none'; base-uri 'none'");self.end_headers()
        try:self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):pass
    def do_GET(self):
        if not self.local():return self.send(403,{'error':'Local access only'})
        app=self.server.app;path=self.path.split('?',1)[0]
        if path=='/api/status':return self.send(200,app.snapshot())
        if re.fullmatch('/api/jobs/[0-9a-f]{32}',path):
            with app.lock:job=copy.deepcopy(app.jobs.get(path.rsplit('/',1)[-1]))
            return self.send(200 if job else 404,job or {'error':'Job not found'})
        match=re.fullmatch(r'/media/([0-9a-f]{32})/(video\.mp4|poster\.png)',path)
        if match:
            file=app.directory/match[1]/match[2]
            if not file.is_file():return self.send(404,{'error':'Media not ready'})
            size=file.stat().st_size;start=0;end=size-1;partial=False
            if self.headers.get('Range'):
                m=re.fullmatch(r'bytes=(\d+)-(\d*)',self.headers['Range'])
                if not m:return self.send(416,{'error':'Invalid byte range'})
                start=int(m[1]);end=min(end,int(m[2])) if m[2] else end;partial=True
                if start>end:return self.send(416,{'error':'Invalid byte range'})
            self.send_response(206 if partial else 200);self.send_header('Content-Type',mimetypes.guess_type(file.name)[0]);self.send_header('Accept-Ranges','bytes');self.send_header('Content-Length',str(end-start+1))
            self.send_header('X-Content-Type-Options','nosniff')
            if partial:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
            self.end_headers()
            try:
                with file.open('rb') as f:
                    f.seek(start);remaining=end-start+1
                    while remaining:
                        data=f.read(min(1024*1024,remaining));self.wfile.write(data);remaining-=len(data)
            except (BrokenPipeError,ConnectionResetError):pass
            return
        files={'/':('index.html','text/html; charset=utf-8'),'/app.js':('app.js','text/javascript; charset=utf-8'),'/style.css':('style.css','text/css; charset=utf-8')}
        if path in files:
            name,kind=files[path];return self.send(200,(ROOT/name).read_bytes(),kind)
        self.send(404,{'error':'Not found'})
    def do_POST(self):
        app=self.server.app
        if not self.local():return self.send(403,{'error':'Local access only'})
        if self.headers.get('Origin') not in (None,f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'):return self.send(403,{'error':'Origin rejected'})
        if not secrets.compare_digest(self.headers.get('X-ThPU-Token',''),app.csrf):return self.send(403,{'error':'Refresh the page before sending.'})
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<=size<=8192:return self.send(413,{'error':'Request too large'})
            if self.headers.get('Content-Type','').split(';')[0]!='application/json':return self.send(415,{'error':'JSON required'})
            data=json.loads(self.rfile.read(size) or b'{}')
            if not isinstance(data,dict):raise ValueError('Expected an object')
            if self.path=='/api/generate':return self.send(202,app.submit(data))
            if self.path=='/api/cancel':app.cancel();return self.send(200,{'state':'cancelling'})
            if self.path=='/api/shutdown':self.send(200,{'state':'stopping'});app.close();threading.Thread(target=self.server.shutdown,daemon=True).start();return
            self.send(404,{'error':'Not found'})
        except (ValueError,UnicodeError) as error:self.send(400,{'error':str(error)})
        except RuntimeError as error:self.send(409,{'error':str(error)})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);args=ap.parse_args()
    config=json.loads(args.config.read_text(encoding='utf-8-sig'));app=Video(config);ownership=acquire(app.directory/'service.lock')
    http=ThreadingHTTPServer(('127.0.0.1',config.get('port',8742)),Handler);http.app=app
    worker=threading.Thread(target=app.supervise,daemon=True);worker.start()
    try:http.serve_forever(poll_interval=.5)
    finally:app.close();worker.join(20);http.server_close();ownership.close()
if __name__=='__main__':main()
