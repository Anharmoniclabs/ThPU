"""Build a persistent worker using the validated matrix and rotation implementations."""
import argparse, hashlib, json, shutil, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parent
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runtime',type=Path,required=True)
    ap.add_argument('--llama',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); old=json.loads((a.runtime/'build.json').read_text())
    for name,sha in old['files'].items():
        if digest(a.runtime/name)!=sha: raise ValueError('Runtime changed: '+name)
    if digest(ROOT.parent/'packed_backend.hpp')!=old['source_sha256']['packed_backend.hpp']:
        raise ValueError('Use the validated packed matrix implementation')
    a.out.mkdir(parents=True,exist_ok=False)
    runtime=a.out/'runtime'; shutil.copytree(a.runtime,runtime)
    source=(ROOT.parent.parent/'generate.cpp').read_text().split('static int generate(',1)[0]
    anchor='static bool accepts(ggml_backend_dev_t, const ggml_tensor * t) {'
    assert source.count(anchor)==1
    source=source.replace(anchor,'#include "packed_backend.hpp"\nstatic std::unique_ptr<thpu_matrix::Backend> matrix;\n'+anchor+'\n    if(matrix && matrix->accepts(t)) return true;')
    anchor='        const auto rope_begin = Clock::now();'
    assert source.count(anchor)==1
    source=source.replace(anchor,'        if(matrix && matrix->accepts(t)) { matrix->compute(t,step); continue; }\n'+anchor)
    (a.out/'resident_backend.inc').write_text(source)
    tree=a.llama.resolve()
    includes=[ROOT,ROOT.parent,ROOT.parent.parent,ROOT.parent.parent.parent/'llm',
              ROOT.parent.parent.parent/'llm/functional',ROOT.parent.parent.parent/'llm/tile/host/native',
              tree/'include',tree/'ggml/include',tree/'ggml/src',a.out]
    subprocess.run(['g++','-std=c++17','-O2','-mfma','-ffp-contract=off','-fno-fast-math','-pthread',
        *['-I'+str(p) for p in includes],str(ROOT.parent.parent/'isa.cpp'),str(ROOT/'worker.cpp'),
        '-L'+str(runtime/'lib'),'-Wl,-rpath,$ORIGIN/lib','-l:libllama.so.0','-l:libggml.so.0',
        '-l:libggml-base.so.0','-l:libggml-cpu.so.0','-o',str(runtime/'resident-worker')],check=True)
    report={'parent_runtime':old,'fabric180_sha256':digest(ROOT.parents[2]/'fabric180/fabric180.hpp'),
            'source_sha256':{p.name:digest(p) for p in ROOT.iterdir() if p.suffix in {'.py','.cpp','.html','.js','.css','.ps1'}},
            'generated_backend_sha256':digest(a.out/'resident_backend.inc'),
            'files':{p.relative_to(runtime).as_posix():digest(p) for p in runtime.rglob('*') if p.is_file() and p.name!='build.json'}}
    (runtime/'build.json').write_text(json.dumps(report,indent=2)+'\n')
    print(runtime)
if __name__=='__main__':main()
