"""Create or restore the checked native engine; model weights are never archived."""
import argparse,gzip,hashlib,io,json,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    make=sub.add_parser('create');make.add_argument('--build',type=Path,required=True);make.add_argument('--source',type=Path,required=True);make.add_argument('--out',type=Path,required=True)
    restore=sub.add_parser('restore');restore.add_argument('--release',type=Path,required=True);restore.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.action=='create':
        build=json.loads((a.build/'build.json').read_text(encoding='utf-8'));runtime=a.build/'bin'
        if 'fabric180_sha256' in build and sha(ROOT.parent/'fabric180/fabric180.hpp')!=build['fabric180_sha256']:
            raise ValueError('Shared fabric source changed after compilation')
        for name,digest in build['files'].items():
            if sha(runtime/name)!=digest:raise ValueError('Runtime changed: '+name)
        for name in ('worker.cpp','matrix.cpp','matrix_test.cpp','thpu_ltx.h'):
            if sha(ROOT/name)!=build['source_sha256'][name]:raise ValueError('Compiled source changed: '+name)
        files={name:(runtime/name).read_bytes() for name in sorted(p.name for p in runtime.iterdir() if p.is_file())}
        # Flatten local SONAME symlinks into checked regular files.
        build['files']={name:hashlib.sha256(data).hexdigest() for name,data in files.items()}
        files={'bin/'+name:data for name,data in files.items()}
        files['build.json']=(json.dumps(build,indent=2)+'\n').encode()
        files['licenses/stable-diffusion-cpp.txt']=(a.source/'LICENSE').read_bytes()
        files['licenses/ggml.txt']=(a.source/'ggml/LICENSE').read_bytes()
        a.out.mkdir(parents=True,exist_ok=False);archive=a.out/'ThPU-LTX23-native-v1-linux-x86_64.tar.gz'
        with archive.open('xb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as gz,tarfile.open(fileobj=gz,mode='w') as tar:
            for name,data in sorted(files.items()):
                info=tarfile.TarInfo(name);info.size=len(data);info.mode=0o755 if name.startswith('bin/thpu-') else 0o644;info.mtime=0
                tar.addfile(info,io.BytesIO(data))
        release={'version':'thpu-ltx23-native-v1','platform':'Ubuntu WSL x86-64 AVX2/FMA','archive':archive.name,'bytes':archive.stat().st_size,'sha256':sha(archive),
                 'files':{name:hashlib.sha256(data).hexdigest() for name,data in files.items()},'upstream_commit':build['upstream_commit'],'ggml_commit':build['ggml_commit']}
        (a.out/'release.json').write_text(json.dumps(release,indent=2)+'\n',encoding='utf-8');print('PACKAGED',archive,release['bytes'],flush=True)
    else:
        release=json.loads(a.release.read_text(encoding='utf-8'));archive=a.release.parent/release['archive']
        if sha(archive)!=release['sha256'] or archive.stat().st_size!=release['bytes']:raise ValueError('Archive mismatch')
        a.out.mkdir(parents=True,exist_ok=False)
        with tarfile.open(archive,'r:gz') as tar:
            entries=tar.getmembers()
            if len(entries)!=len(release['files']) or {e.name for e in entries}!=set(release['files']):raise ValueError('Unexpected archive entries')
            for entry in entries:
                target=(a.out/entry.name).resolve()
                if not entry.isfile() or not target.is_relative_to(a.out.resolve()):raise ValueError('Unsafe archive entry')
                data=tar.extractfile(entry).read()
                if hashlib.sha256(data).hexdigest()!=release['files'][entry.name]:raise ValueError('File mismatch: '+entry.name)
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data);target.chmod(entry.mode)
        print('RESTORED',a.out,flush=True)
if __name__=='__main__':main()
