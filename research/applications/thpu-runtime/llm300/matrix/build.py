"""Build an opt-in matrix runtime beside the verified RoPE-only runtime."""
import argparse,hashlib,json,os,shutil,subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runtime',type=Path,required=True)
    ap.add_argument('--llama',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    source=args.runtime.resolve(); tree=args.llama.resolve(); out=args.out.resolve()
    manifest=json.loads((source/'build.json').read_text())
    for name,sha in manifest['files'].items():
        if digest(source/name)!=sha: raise ValueError('Runtime hash mismatch: '+name)
    if out.exists(): raise ValueError('Use a new versioned output directory')
    out.mkdir(parents=True)
    runtime=out/'runtime'; shutil.copytree(source,runtime)
    code=(ROOT.parent/'generate.cpp').read_text()
    def replace(old,new):
        nonlocal code
        if code.count(old)!=1: raise ValueError('Source anchor mismatch: '+old[:60])
        code=code.replace(old,new)
    replace('static bool accepts(ggml_backend_dev_t, const ggml_tensor * t) {',
        '#include "packed_backend.hpp"\nstatic std::unique_ptr<thpu_matrix::Backend> matrix;\n'
        'static bool accepts(ggml_backend_dev_t, const ggml_tensor * t) {\n'
        '    if(matrix && matrix->accepts(t)) return true;')
    replace('        const auto rope_begin = Clock::now();',
        '        if(matrix && matrix->accepts(t)) { matrix->compute(t,step); continue; }\n'
        '        const auto rope_begin = Clock::now();')
    replace('        if (!accepts(nullptr,t)) return GGML_STATUS_FAILED;',
        '        if (!accepts(nullptr,t)) { std::fprintf(stderr,"UNSUPPORTED op=%s name=%s weight=%s dims=%lld,%lld,%lld type=%s\\n",\n'
        '            ggml_op_name(t->op),t->name,t->src[0]?t->src[0]->name:"none",\n'
        '            (long long)t->ne[0],(long long)t->ne[1],(long long)t->ne[2],ggml_type_name(t->type)); return GGML_STATUS_FAILED; }')
    replace("    if (mode=='L') limb=std::make_unique<LimbEngine>();",
        "    if (mode=='L') {\n        limb=std::make_unique<LimbEngine>();\n"
        '        matrix=std::make_unique<thpu_matrix::Backend>(\n'
        '            thpu_matrix::configured_tiles(4),\n'
        '            thpu_matrix::configured_workers(3),\n'
        '            thpu_matrix::option("THPU_EXPERT_LAYERS",1,0,64),\n'
        '            thpu_matrix::option("THPU_VALUE_PROJECTION",1,0,1),\n'
        '            size_t(thpu_matrix::option("THPU_MATRIX_CACHE_MIB",512,64,2048))*1024*1024,"matrix.tsv");\n    }')
    replace('        const auto begin = Clock::now();',
        '        const auto matrix_before=matrix?matrix->operations:0;\n'
        '        const auto begin = Clock::now();')
    replace('        float *logits = llama_get_logits_ith(ctx,-1);',
        '        if(matrix) require(matrix->operations-matrix_before == (3*matrix->layers + unsigned(matrix->value_projection))*((n+63)/64),\n'
        '                           "Requested matrix operators were not all routed");\n'
        '        float *logits = llama_get_logits_ith(ctx,-1);')
    replace('    llama_free(ctx); llama_model_free(model); llama_backend_free();',
        '    matrix.reset();\n    llama_free(ctx); llama_model_free(model); llama_backend_free();')
    (out/'generate_matrix.cpp').write_text(code)
    include=[ROOT,ROOT.parent,ROOT.parent.parent/'llm',ROOT.parent.parent/'llm/functional',
             ROOT.parent.parent/'llm/tile/host/native',tree/'include',tree/'ggml/include',tree/'ggml/src',out]
    common=['g++','-std=c++17','-O2','-mfma','-ffp-contract=off','-fno-fast-math','-pthread',
            *['-I'+str(p) for p in include],str(ROOT.parent/'isa.cpp')]
    link=['-L'+str(runtime/'lib'),'-Wl,-rpath,$ORIGIN/lib',
          '-l:libllama.so.0','-l:libggml.so.0','-l:libggml-base.so.0','-l:libggml-cpu.so.0']
    for name,path in [('generate',out/'generate_matrix.cpp'),('matrix-test',ROOT/'operator_test.cpp')]:
        subprocess.run([*common,str(path),*link,'-o',str(runtime/name)],check=True)
    report={'upstream_archive_sha256':manifest['upstream_archive_sha256'],
            'fabric180_sha256':digest(ROOT.parents[1]/'fabric180/fabric180.hpp'),
            'parent_runtime':manifest,'source_sha256':{p.name:digest(p) for p in ROOT.iterdir() if p.suffix in {'.py','.cpp','.hpp'}},
            'generated_runner_sha256':digest(out/'generate_matrix.cpp'),
            'files':{p.relative_to(runtime).as_posix():digest(p) for p in runtime.rglob('*') if p.is_file() and p.name!='build.json'}}
    (runtime/'build.json').write_text(json.dumps(report,indent=2)+'\n')
    print(runtime,flush=True)
if __name__=='__main__': main()
