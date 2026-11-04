"""Resume and SHA-256 verify the pinned 314B GGUF shards; no model code executes."""
import argparse
import hashlib
import json
from pathlib import Path,PurePosixPath
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
import threading
from locking import acquire

MANIFEST=Path(__file__).with_name('checkpoint.json')
def digest(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=3)
    args=ap.parse_args()
    if not 1<=args.workers<=4: ap.error('Use 1 to 4 download workers')
    manifest=json.loads(MANIFEST.read_text(encoding='utf-8-sig'))
    root=args.directory.resolve()
    root.mkdir(parents=True,exist_ok=True)
    marker=root/'checkpoint.json'
    if marker.exists() and json.loads(marker.read_text(encoding='utf-8-sig')) != manifest:
        raise ValueError('This directory belongs to a different checkpoint')
    if not marker.exists() and any(root.iterdir()):
        raise ValueError('Use a new directory or one with this checkpoint manifest')
    marker.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    process_lock=acquire(root/'download.lock')
    remaining=0
    for row in manifest['files']:
        name=PurePosixPath(row['path']).name
        final=root/name
        partial=final.with_suffix('.gguf.partial')
        current=final if final.exists() else partial
        size=current.stat().st_size if current.exists() else 0
        if size>row['bytes']: raise ValueError(f'Oversized checkpoint file: {current}')
        remaining+=row['bytes']-size
    if shutil.disk_usage(root).free < remaining+(4<<30):
        raise OSError('Need checkpoint remaining bytes plus 4 GiB free space')
    report={'state':'downloading','revision':manifest['revision'],'total_bytes':manifest['total_bytes'],
            'started':time.time(),'files':[],'transfers':{}}
    lock=threading.RLock()
    def save():
        with lock:
            temp=root/'download-status.tmp'
            temp.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
            temp.replace(root/'download-status.json')
    save()
    def transfer(row):
            name=PurePosixPath(row['path']).name
            final=root/name
            partial=final.with_suffix('.gguf.partial')
            url=f"https://huggingface.co/{manifest['repository']}/resolve/{manifest['revision']}/{row['path']}"
            if not final.exists():
                command=['curl.exe' if __import__('os').name=='nt' else 'curl','--fail','--location','--retry','5',
                    '--connect-timeout','30','--speed-time','120','--speed-limit','1024','--continue-at','-',
                    '--silent','--show-error','--output',str(partial),url]
                with (root/(name+'.download.log')).open('ab') as log:
                    process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                    while process.poll() is None:
                        with lock:
                            report['transfers'][name]={'expected_bytes':row['bytes'],
                                'bytes':partial.stat().st_size if partial.exists() else 0}
                            report['heartbeat']=time.time()
                            save()
                        time.sleep(5)
                if process.returncode: raise RuntimeError(f'curl failed ({process.returncode}); inspect download.log')
                if partial.stat().st_size!=row['bytes'] or digest(partial)!=row['sha256']:
                    raise ValueError(f'Checkpoint verification failed: {name}')
                partial.replace(final)
            elif final.stat().st_size!=row['bytes'] or digest(final)!=row['sha256']:
                raise ValueError(f'Existing checkpoint verification failed: {name}')
            with lock:
                report['transfers'].pop(name,None)
                report['files'].append({'path':name,'bytes':row['bytes'],'sha256':row['sha256'],'verified':True})
                save()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(transfer,manifest['files']))
        report.update(state='verified',finished=time.time())
        save()
    except Exception as error:
        report.update(state='failed',error=str(error),finished=time.time())
        save()
        raise

if __name__=='__main__': main()
