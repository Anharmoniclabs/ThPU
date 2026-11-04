"""Hidden Windows sign-in supervisor; restarts only its own WSL web service."""
import argparse, json, os, subprocess, sys, time, urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent.parent))
from locking import acquire, atomic_json
def status(port):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/status',timeout=4) as response:
        value=json.load(response)
    if value.get('application')!='thpu-resident-v1':raise ValueError('Port belongs to another application')
    return value
def shutdown(port):
    state=status(port)
    request=urllib.request.Request(f'http://127.0.0.1:{port}/api/shutdown',data=b'{}',
        headers={'Content-Type':'application/json','X-ThPU-Token':state['csrf']})
    with urllib.request.urlopen(request,timeout=4) as response:return json.load(response)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args()
    config=json.loads(a.config.read_text(encoding='utf-8-sig'));folder=a.config.parent
    try:lock=acquire(folder/'supervisor.lock')
    except RuntimeError:return
    stop=folder/'stop';stop.unlink(missing_ok=True)
    receipt={'started':time.time(),'pid':os.getpid(),'service_starts':0,'startup_enabled':False}
    delay=3
    with (folder/'supervisor.log').open('a',encoding='utf-8') as log:
        while not stop.exists():
            try:
                existing=status(config['port'])
            except Exception:existing=None
            child=None
            if not existing:
                child=subprocess.Popen(['wsl.exe','-d','Ubuntu','--exec','python3','-B',config['server_linux'],
                    '--config',config['config_linux']],stdout=log,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW)
                receipt['service_starts']+=1
            started=time.monotonic();failed_since=None
            while not stop.exists() and (not child or child.poll() is None):
                receipt.update(heartbeat=time.time(),startup_enabled=Path(config['startup_link']).is_file())
                try:
                    state=status(config['port']);receipt['model_state']=state['state'];receipt['worker_pid']=state.get('worker_pid')
                    if state['state']=='ready':
                        receipt['last_ready']=time.time();delay=3
                    if state['state']=='failed':
                        failed_since=failed_since or time.monotonic()
                        if time.monotonic()-failed_since>60:shutdown(config['port']);break
                    else:failed_since=None
                except Exception as e:
                    receipt['model_state']='connecting';receipt['last_connection_error']=str(e)
                    if not child:break
                atomic_json(folder/'supervisor-status.json',receipt)
                time.sleep(2)
            if stop.exists():
                try:shutdown(config['port'])
                except Exception:pass
            if child:
                try:child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    # The HTTP service has a separate lock; never start overlapping model owners.
                    log.write('WSL launcher did not exit after shutdown; retaining ownership until it does.\n');log.flush()
                    if stop.exists():break
                    child.wait()
            if stop.exists():break
            log.write(f'Service ended; retrying after {delay}s\n');log.flush()
            for _ in range(delay):
                if stop.exists():break
                time.sleep(1)
            delay=min(60,delay*2)
    receipt.update(stopped=time.time(),model_state='stopped');atomic_json(folder/'supervisor-status.json',receipt);lock.close()
if __name__=='__main__':main()
