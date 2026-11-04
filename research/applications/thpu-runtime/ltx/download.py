"""Download only the pinned LTX components; keep all weights outside Git."""
import argparse,concurrent.futures,hashlib,json,shutil,threading,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');temp.replace(path)

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def download(item,root):
    target=root/Path(item['file']).name;part=target.with_suffix(target.suffix+'.part');state=target.with_suffix(target.suffix+'.ranges.json')
    if target.exists():
        if target.stat().st_size!=item['bytes'] or digest(target)!=item['sha256']:raise ValueError('Existing file does not match: '+target.name)
        print('VERIFIED',target.name,flush=True);return
    chunk=128*1024*1024;count=(item['bytes']+chunk-1)//chunk
    if part.exists():
        progress=json.loads(state.read_text(encoding='utf-8'))
        if progress['sha256']!=item['sha256'] or progress['chunk']!=chunk or part.stat().st_size!=item['bytes']:raise ValueError('Partial file does not match manifest')
    else:
        if shutil.disk_usage(root).free<item['bytes']+2*1024**3:raise ValueError('Insufficient space for '+target.name)
        with part.open('xb') as f:f.truncate(item['bytes'])
        progress={'sha256':item['sha256'],'chunk':chunk,'done':[]};write(state,progress)
    lock=threading.Lock();started=time.monotonic()
    url=f"https://huggingface.co/{item['repo']}/resolve/{item['revision']}/{item['file']}"
    def fetch(index):
        start=index*chunk;end=min(start+chunk,item['bytes'])-1
        for attempt in range(5):
            try:
                request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
                with urllib.request.urlopen(request,timeout=90) as response,part.open('r+b') as output:
                    if response.status!=206 or response.headers.get('Content-Range')!=f"bytes {start}-{end}/{item['bytes']}":raise ValueError('Server returned an unexpected byte range')
                    output.seek(start);written=0
                    while data:=response.read(1024*1024):
                        if written+len(data)>end-start+1:raise ValueError('Oversized byte range')
                        output.write(data);written+=len(data)
                    if written!=end-start+1:raise OSError('Incomplete byte range')
                with lock:
                    progress['done'].append(index);write(state,progress)
                    if len(progress['done'])%8==0 or len(progress['done'])==count:print('DOWNLOAD',target.name,len(progress['done']),count,round(time.monotonic()-started,1),'seconds',flush=True)
                return
            except (OSError,ValueError) as error:
                if attempt==4:raise
                print('RETRY',target.name,index,type(error).__name__,flush=True);time.sleep(1+attempt)
    pending=[i for i in range(count) if i not in progress['done']]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(fetch,pending))
    print('HASHING',target.name,flush=True)
    if digest(part)!=item['sha256']:raise ValueError('SHA256 mismatch: '+target.name)
    part.replace(target);print('READY',target.name,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True);manifest=json.loads((ROOT/'models.json').read_text(encoding='utf-8'))
    for item in manifest['files']:download(item,args.out)
    write(args.out/'verified-models.json',{'manifest':manifest,'files':{i['role']:{'name':Path(i['file']).name,'bytes':i['bytes'],'sha256':i['sha256'],'mtime_ns':(args.out/Path(i['file']).name).stat().st_mtime_ns} for i in manifest['files']}})
    print('ALL MODEL FILES VERIFIED',flush=True)
if __name__=='__main__':main()
