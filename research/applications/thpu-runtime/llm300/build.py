"""Build the Grok bridge against the verified offline runtime and pinned llama headers (Linux x86-64)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

ROOT=Path(__file__).resolve().parent
ARCHIVE_SHA='832db0699007f1be95a7e41ef12e88926b02ba836461e36a36372db2760c1a2e'
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive',type=Path,required=True)
    ap.add_argument('--release',type=Path,required=True,help='Verified restored ThPU-Runtime directory')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if digest(args.archive)!=ARCHIVE_SHA: raise ValueError('Wrong upstream source archive')
    listing=json.loads((args.release/'files.json').read_text())
    for row in listing['files']:
        if row['path'].startswith('llm/bin/lib/'):
            p=args.release/row['path']
            if p.stat().st_size!=row['bytes'] or digest(p)!=row['sha256']:
                raise ValueError('Released library verification failed: '+row['path'])
    if args.out.exists(): raise ValueError('Use a fresh output directory')
    args.out.mkdir(parents=True)
    with tarfile.open(args.archive) as tar: tar.extractall(args.out/'source',filter='data')
    tree=args.out/'source/llama_cpp_python-0.3.36/vendor/llama.cpp'
    runtime=args.out/'runtime'
    shutil.copytree(args.release/'llm/bin/lib',runtime/'lib')
    # Headers and shipped libraries come from the same pinned offline release.
    common=['g++','-std=c++17','-O2','-ffp-contract=off','-fno-fast-math',
            str(ROOT/'isa.cpp'), *['-I'+str(p) for p in
                (tree/'include',tree/'ggml/include',tree/'ggml/src',ROOT/'../llm',ROOT/'../llm/functional',ROOT/'../llm/tile/host/native')]]
    link=['-L'+str(runtime/'lib'),'-Wl,-rpath,$ORIGIN/lib',
          '-l:libllama.so.0','-l:libggml.so.0','-l:libggml-base.so.0','-l:libggml-cpu.so.0']
    for name,source in [('generate','generate.cpp'),('operator-test','operator_test.cpp')]:
        subprocess.run([*common,str(ROOT/source),*link,'-o',str(runtime/name)],check=True)
    subprocess.run(['gcc','-shared','-fPIC','-O2',str(ROOT/'demand_mmap.c'),'-ldl','-pthread',
                    '-o',str(runtime/'lib/libthpu_demand_mmap.so')],check=True)
    subprocess.run(['gcc','-O2',str(ROOT/'demand_mmap_test.c'),'-o',str(runtime/'demand-test')],check=True)
    report={'upstream_archive_sha256':ARCHIVE_SHA,'files':{p.relative_to(runtime).as_posix():digest(p)
            for p in runtime.rglob('*') if p.is_file()}}
    (runtime/'build.json').write_text(json.dumps(report,indent=2)+'\n')
    print(runtime,flush=True)
    subprocess.run([runtime/'operator-test'],check=True)
    subprocess.run([runtime/'demand-test'],env=dict(os.environ,LD_PRELOAD=str(runtime/'lib/libthpu_demand_mmap.so')),check=True)

if __name__=='__main__': main()
