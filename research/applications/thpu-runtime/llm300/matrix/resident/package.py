"""Archive the checked resident native runtime; app source remains in Git."""
import argparse,gzip,hashlib,io,json,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--runtime',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    build=json.loads((a.runtime/'build.json').read_text())
    for name,sha in build['files'].items():
        if hashlib.sha256((a.runtime/name).read_bytes()).hexdigest()!=sha:raise ValueError(name)
    for name in ('worker.cpp','build.py'):
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=build['source_sha256'][name]:raise ValueError(name)
    a.out.mkdir(parents=True,exist_ok=False);archive=a.out/'ThPU-Grok314-resident-v2-linux-x86_64.tar.gz'
    files={name:a.runtime/name for name in [*build['files'],'build.json']}
    files['licenses/llama-cpp.txt']=ROOT.parent.parent.parent/'llm/licenses/llama-cpp.txt'
    with archive.open('xb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as gz,tarfile.open(fileobj=gz,mode='w') as tar:
        for name,path in sorted(files.items()):
            data=path.read_bytes();info=tarfile.TarInfo('runtime/'+name);info.size=len(data)
            info.mode=0o755 if name in {'resident-worker','generate','matrix-test','operator-test','demand-test'} else 0o644
            info.mtime=0;info.uid=info.gid=0;info.uname=info.gname='';tar.addfile(info,io.BytesIO(data))
    report={'archive':archive.name,'bytes':archive.stat().st_size,'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
            'version':'thpu-grok314-resident-v2','platform':'Linux x86-64 AVX2/FMA',
            'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.iterdir() if p.is_file()},
            'worker_sha256':build['files']['resident-worker']}
    (a.out/'release.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
