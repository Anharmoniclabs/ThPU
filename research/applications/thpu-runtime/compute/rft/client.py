"""Call the installed canonical engine over its private per-user Unix socket."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import time
import uuid
from benchmark import request

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def ensure(runtime,state):
    state.mkdir(parents=True,exist_ok=True,mode=0o700)
    socket_path=state/'rft.sock';exe=(runtime/'thpu/rftmwd').resolve(strict=True)
    manifest=json.loads((runtime/'runtime.json').read_text())
    for name,expected in manifest['files'].items():
        if digest(runtime/name)!=expected:raise ValueError('Installed runtime checksum mismatch: '+name)
    with (state/'launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            if request(socket_path,'PING')['pong']:
                owner=json.loads((state/'owner.json').read_text());pid=owner['pid']
                if Path(f'/proc/{pid}/exe').resolve()!=exe:raise RuntimeError('Socket owner does not match installed engine')
                return socket_path,pid
        except (FileNotFoundError,ConnectionRefusedError):pass
        if socket_path.exists() and not stat.S_ISSOCK(socket_path.stat().st_mode):raise RuntimeError('Non-socket occupies runtime address')
        env=os.environ.copy();env.pop('THPU_TEST_GRAM_SCALE',None)
        env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with (state/'daemon.log').open('ab') as log:
            process=subprocess.Popen([str(exe),'--socket',str(socket_path)],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        for _ in range(200):
            if process.poll() is not None:raise RuntimeError('Canonical daemon exited; inspect '+str(state/'daemon.log'))
            try:
                if request(socket_path,'PING')['pong']:
                    (state/'owner.json').write_text(json.dumps({'pid':process.pid,'executable':str(exe),'started':time.time()})+'\n')
                    return socket_path,process.pid
            except (OSError,RuntimeError):pass
            time.sleep(.025)
        process.terminate();raise RuntimeError('Canonical daemon startup timeout')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['start','status','forward'])
    ap.add_argument('--runtime',type=Path,default=Path.home()/'.local/share/thpu-rft-v1/installed')
    ap.add_argument('--state',type=Path,default=Path.home()/'.local/state/thpu-rft')
    ap.add_argument('--input',type=Path);ap.add_argument('--out',type=Path)
    args=ap.parse_args();samples=None
    if args.action=='status':
        try:
            owner=json.loads((args.state/'owner.json').read_text())
            ready=bool(request(args.state/'rft.sock','PING')['pong'])
            print(json.dumps({'ready':ready,'pid':owner['pid'],'backend':'thpu_cpu_toeplitz_fftw'}))
        except (OSError,RuntimeError):print(json.dumps({'ready':False}))
        return
    if args.action=='forward':
        if not args.input:raise ValueError('Forward requires --input JSON containing 1-1024 real samples')
        input_bytes=args.input.read_bytes();input_sha256=hashlib.sha256(input_bytes).hexdigest()
        samples=json.loads(input_bytes)
        if not isinstance(samples,list) or not 1<=len(samples)<=1024 or any(type(x) not in (int,float) or not math.isfinite(x) for x in samples):raise ValueError('Input must be 1-1024 finite real samples')
        folder=args.out or args.state/'jobs'/uuid.uuid4().hex
        folder.mkdir(parents=True,exist_ok=False)
    socket_path,pid=ensure(args.runtime,args.state)
    if samples is None:
        print(json.dumps({'ready':True,'pid':pid,'backend':'thpu_cpu_toeplitz_fftw','socket':str(socket_path)}));return
    setup=request(socket_path,f'RFT.PREPARE {len(samples)}')
    before=request(socket_path,f'THPU.STATS {len(samples)}')
    start=time.perf_counter();answer=request(socket_path,'RFT.FORWARD '+' '.join(format(x,'.17g') for x in samples));elapsed=(time.perf_counter()-start)*1000
    after=request(socket_path,f'THPU.STATS {len(samples)}')
    assert answer['fallbacks']==0 and after['preparations']==1
    assert len(answer['coeffs'])==len(samples) and all(math.isfinite(v) for pair in answer['coeffs'] for v in pair)
    assert not any(samples) or after['gram_calls']>before['gram_calls']
    assert digest(args.input)==input_sha256, 'Input changed during transform'
    (folder/'coefficients.json').write_text(json.dumps(answer['coeffs'])+'\n')
    receipt={'backend':after['backend'],'operation':'canonical_rft_forward','consumer':'rftmwd RFT.FORWARD',
             'pid':pid,'samples':len(samples),'input_sha256':input_sha256,'coefficients_sha256':digest(folder/'coefficients.json'),
             'setup_us':setup['setup_us'],'engine_us':answer['engine_us'],'caller_ms':elapsed,
             'stats_before':before,'stats_after':after,'gram_calls_this_request':after['gram_calls']-before['gram_calls'],
             'tile_instructions_executed':False,'trained_weights_modified':False}
    (folder/'result.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({**receipt,'directory':str(folder)}))

if __name__=='__main__':main()
