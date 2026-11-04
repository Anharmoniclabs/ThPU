"""Package the verified native compact runtime without weights or user state."""
import argparse,gzip,hashlib,io,json,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--runtime',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    build=json.loads((a.runtime/'build.json').read_text())
    for name,sha in build['files'].items():
        if digest(a.runtime/name)!=sha:raise ValueError('Runtime changed: '+name)
    for name,sha in build['source_sha256'].items():
        if digest(ROOT/name)!=sha:raise ValueError('Compiled source changed: '+name)
    a.out.mkdir(parents=True,exist_ok=False);archive=a.out/'ThPU-Grok314-compact-v1-linux-x86_64.tar.gz'
    files={name:a.runtime/name for name in [*build['files'],'build.json']}
    files['licenses/llama-cpp.txt']=ROOT.parent.parent.parent/'llm/licenses/llama-cpp.txt'
    with archive.open('xb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as gz,tarfile.open(fileobj=gz,mode='w') as tar:
        for name,path in sorted(files.items()):
            data=path.read_bytes();info=tarfile.TarInfo('runtime/'+name);info.size=len(data)
            info.mode=0o755 if '/' not in name and name!='build.json' else 0o644
            info.mtime=0;info.uid=info.gid=0;info.uname=info.gname='';tar.addfile(info,io.BytesIO(data))
    release={'archive':archive.name,'bytes':archive.stat().st_size,'sha256':digest(archive),
        'version':'thpu-grok314-compact-v1','platform':'Linux x86-64 AVX2/FMA',
        'worker_sha256':build['files']['resident-worker'],
        'source_sha256':{p.name:digest(p) for p in ROOT.iterdir() if p.is_file()},
        'resident_entry_point_sha256':digest(ROOT.parent/'resident/worker.cpp')}
    (a.out/'release.json').write_text(json.dumps(release,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:v for k,v in release.items() if k!='source_sha256'},indent=2))
if __name__=='__main__':main()
