"""Package a verified matrix runtime without model weights or machine paths."""
import argparse,gzip,hashlib,io,json,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runtime',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--version',default='matrix-v6')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    build=json.loads((args.runtime/'build.json').read_text())
    for name,sha in build['files'].items():
        if hashlib.sha256((args.runtime/name).read_bytes()).hexdigest()!=sha: raise ValueError(name)
    for name,sha in build['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha: raise ValueError('Source changed: '+name)
    if not all(c.isalnum() or c=='-' for c in args.version): raise ValueError('Invalid archive version')
    archive=args.out/('ThPU-Grok314-'+args.version+'-linux-x86_64.tar.gz')
    with archive.open('xb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as zipped,tarfile.open(fileobj=zipped,mode='w') as tar:
        paths={name:(args.runtime/name) for name in [*build['files'],'build.json']}
        paths['licenses/llama-cpp.txt']=ROOT.parent.parent/'llm/licenses/llama-cpp.txt'
        for name,path in sorted(paths.items()):
            data=path.read_bytes();info=tarfile.TarInfo('runtime/'+name)
            info.size=len(data);info.mode=0o755 if name in {'generate','matrix-test','operator-test','demand-test'} else 0o644
            info.mtime=0;info.uid=info.gid=0;info.uname=info.gname='';tar.addfile(info,io.BytesIO(data))
    release={'archive':archive.name,'bytes':archive.stat().st_size,'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
             'platform':'Linux x86-64 AVX2/FMA','version':'thpu-grok314-'+args.version,
             'source_sha256':build['source_sha256'],'upstream_archive_sha256':build['upstream_archive_sha256']}
    (args.out/'release.json').write_text(json.dumps(release,indent=2)+'\n')
    print(json.dumps(release,indent=2))
if __name__=='__main__':main()
