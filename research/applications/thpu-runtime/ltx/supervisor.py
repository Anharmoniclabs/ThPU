"""Per-user Windows supervisor for the local LTX video service."""
import argparse,json,os,subprocess,sys,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'llm300'))
from locking import acquire,atomic_json

def status(port):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/status',timeout=4) as response:value=json.load(response)
    if value.get('application')!='thpu-ltx-v1':raise ValueError('Port belongs to another application')
    return value
def shutdown(port):
    value=status(port);request=urllib.request.Request(f'http://127.0.0.1:{port}/api/shutdown',data=b'{}',headers={'Content-Type':'application/json','X-ThPU-Token':value['csrf']})
    with urllib.request.urlopen(request,timeout=4) as response:return json.load(response)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args()
    config=json.loads(a.config.read_text(encoding='utf-8-sig'));folder=a.config.parent
    try:ownership=acquire(folder/'supervisor.lock')
    except RuntimeError:return
    stop=folder/'stop';stop.unlink(missing_ok=True);receipt={'pid':os.getpid(),'started':time.time(),'service_starts':0};delay=3
    with (folder/'supervisor.log').open('a',encoding='utf-8') as log:
        while not stop.exists():
            try:existing=status(config['port'])
            except (OSError,ValueError):existing=None
            child=None
            if not existing:
                child=subprocess.Popen(['wsl.exe','-d','Ubuntu','--exec','python3','-B',config['server_linux'],'--config',config['config_linux']],stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW);receipt['service_starts']+=1
            while not stop.exists() and (not child or child.poll() is None):
                receipt.update(heartbeat=time.time(),startup_enabled=Path(config['startup_link']).is_file())
                try:
                    value=status(config['port']);receipt.update(model_state=value['state'],worker_pid=value.get('worker_pid'))
                    if value['state']=='ready':delay=3;receipt['last_ready']=time.time()
                except (OSError,ValueError):
                    receipt['model_state']='connecting'
                    if not child:break
                atomic_json(folder/'supervisor-status.json',receipt);time.sleep(2)
            if stop.exists():
                try:shutdown(config['port'])
                except (OSError,ValueError):pass
            if child:
                try:child.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    if stop.exists():break
                    child.wait()
            if stop.exists():break
            time.sleep(delay);delay=min(60,delay*2)
    receipt.update(model_state='stopped',stopped=time.time());atomic_json(folder/'supervisor-status.json',receipt);ownership.close()
if __name__=='__main__':main()
