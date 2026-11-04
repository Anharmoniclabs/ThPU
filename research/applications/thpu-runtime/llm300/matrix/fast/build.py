"""Build compact QMUL dispatch without changing the preserved matrix source."""
import argparse,hashlib,json,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--runtime',type=Path,required=True);ap.add_argument('--matrix-build',type=Path,required=True)
    ap.add_argument('--llama',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    parent=json.loads((a.runtime/'build.json').read_text())
    for name,sha in parent['files'].items():
        if digest(a.runtime/name)!=sha:raise ValueError(name)
    a.out.mkdir(parents=True,exist_ok=False);runtime=a.out/'runtime';shutil.copytree(a.runtime,runtime)
    original=(ROOT.parent/'packed_backend.hpp').read_text()
    code=original.replace('#pragma once','#pragma once\n#include "packed_qmul.h"')
    anchor='    tgpu_wire_inputs request[256]{};'
    assert code.count(anchor)==1
    code=code.replace(anchor,anchor+'\n    int16_t packed[256]{};\n    bool compact=option("THPU_COMPACT_QMUL",1,0,1);')
    anchor='        for(int i=0;i<256;++i) {\n            request[i].a='
    assert code.count(anchor)==1
    code=code.replace(anchor,'        if(compact) {\n            thpu_packed_receipt receipt{};\n            const auto before=thpu_fabric_completed(fabric,address);\n'
        '            check(!thpu_fabric_qmul_i8(fabric,address,coeff,input,packed,256,&receipt),"Compact QMUL failed");\n'
        '            check(receipt.valid_count==256 && !receipt.saturation && !receipt.illegal && receipt.first_cycle==before+1 && receipt.last_cycle==before+256,"Invalid compact tile receipt");\n'
        '            if(fault) std::fill_n(packed,256,int16_t(0));\n            return;\n        }\n'+anchor)
    anchor='value+=returned[i].result;'
    assert code.count(anchor)==1;code=code.replace(anchor,'value+=compact?packed[i]:returned[i].result;')
    (a.out/'packed_backend.hpp').write_text(code)
    # Both entry points use this generated header; arithmetic reduction is unchanged.
    for name in ('resident_backend.inc',):
        shutil.copyfile(a.runtime.parent/name,a.out/name)
    shutil.copyfile(a.matrix_build/'generate_matrix.cpp',a.out/'generate_matrix.cpp')
    tree=a.llama;includes=[a.out,ROOT,ROOT.parent,ROOT.parent.parent,ROOT.parent.parent.parent/'llm',
        ROOT.parent.parent.parent/'llm/functional',ROOT.parent.parent.parent/'llm/tile/host/native',tree/'include',tree/'ggml/include',tree/'ggml/src']
    flags=['g++','-std=c++17','-O2','-mavx2','-mfma','-ffp-contract=off','-fno-fast-math','-pthread',*['-I'+str(p) for p in includes],str(ROOT/'isa_fast.cpp')]
    link=['-L'+str(runtime/'lib'),'-Wl,-rpath,$ORIGIN/lib','-l:libllama.so.0','-l:libggml.so.0','-l:libggml-base.so.0','-l:libggml-cpu.so.0']
    for name,source in [('resident-worker',ROOT.parent/'resident/worker.cpp'),('matrix-test',ROOT.parent/'operator_test.cpp'),('packed-isa-test',ROOT/'isa_test.cpp')]:
        subprocess.run([*flags,str(source),*link,'-o',str(runtime/name)],check=True)
    report={'parent_runtime':parent,'original_matrix_header_sha256':digest(ROOT.parent/'packed_backend.hpp'),
        'fabric180_sha256':digest(ROOT.parents[2]/'fabric180/fabric180.hpp'),
        'generated_matrix_header_sha256':digest(a.out/'packed_backend.hpp'),
        'source_sha256':{p.name:digest(p) for p in ROOT.iterdir() if p.is_file()},
        'files':{p.relative_to(runtime).as_posix():digest(p) for p in runtime.rglob('*') if p.is_file() and p.name!='build.json'}}
    (runtime/'build.json').write_text(json.dumps(report,indent=2)+'\n');print(runtime)
if __name__=='__main__':main()
