"""Build the pinned native LTX engine with a scoped ThPU projection hook."""
import argparse,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
UPSTREAM='984eb0686cbf5b7fc4f0063d9e0b1fb38d5c4f82'
GGML='ccb88f810be05bccc9621e706354611ccc2462c7'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def run(*args,**kwargs):return subprocess.run(args,check=True,**kwargs)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--build',type=Path,required=True)
    ap.add_argument('--jobs',type=int,choices=(1,2),default=2);a=ap.parse_args()
    tree=a.source.resolve();build=a.build.resolve();build.mkdir(parents=True,exist_ok=True)
    for path,commit in ((tree,UPSTREAM),(tree/'ggml',GGML)):
        if subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()!=commit:raise ValueError('Unexpected source revision')
    core=ROOT.parents[2]/'optiplex-compact-2026-11-04/generated-packed-backend.hpp'
    if sha(core)!='3e22557e034a2ed79ac87f3117d3e85501df49a3b2d0d7d5151186b722ff209d':raise ValueError('Verified native matrix source changed')
    code=core.read_text(encoding='utf-8').split('class Backend {')[0]+'\n}\n'
    (build/'matrix_core.hpp').write_text(code,encoding='utf-8')
    filename='src/core/ggml_extend.cpp'
    original=subprocess.check_output(['git','-C',str(tree),'show',UPSTREAM+':'+filename]).decode('utf-8')
    start=original.index('ggml_tensor* ggml_ext_linear(');end=original.index('ggml_tensor* ggml_ext_linear_i8_tensorwise(',start)
    section=original[start:end]
    if section.count('ggml_mul_mat(ctx, w, x)')!=2:raise ValueError('LTX linear hook anchor changed')
    section=section.replace('ggml_mul_mat(ctx, w, x)','thpu_ltx_mul_mat(ctx, w, x)')
    patched='#include "thpu_ltx.h"\n'+original[:start]+section+original[end:]
    current=(tree/filename).read_text(encoding='utf-8')
    if current not in (original,patched):raise ValueError('Unrecognized local changes in ggml_extend.cpp')
    (tree/filename).write_text(patched,encoding='utf-8')
    original_cmake=subprocess.check_output(['git','-C',str(tree),'show',UPSTREAM+':CMakeLists.txt']).decode('utf-8')
    extension='''
# Local ThPU integration; the upstream checkout is not published.
target_sources(stable-diffusion PRIVATE "${THPU_ROOT}/matrix.cpp" "${THPU_ROOT}/../llm300/matrix/fast/isa_fast.cpp")
target_include_directories(stable-diffusion PRIVATE "${THPU_ROOT}" "${CMAKE_BINARY_DIR}" "${THPU_ROOT}/../llm300/matrix/fast" "${THPU_ROOT}/../llm300" "${THPU_ROOT}/../llm/functional" "${THPU_ROOT}/../llm/tile/host/native" "${CMAKE_SOURCE_DIR}/ggml/src")
set_source_files_properties("${THPU_ROOT}/matrix.cpp" "${THPU_ROOT}/../llm300/matrix/fast/isa_fast.cpp" PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-ffp-contract=off;-fno-fast-math")
add_executable(thpu-ltx-worker "${THPU_ROOT}/worker.cpp")
target_link_libraries(thpu-ltx-worker PRIVATE stable-diffusion Threads::Threads)
target_include_directories(thpu-ltx-worker PRIVATE "${THPU_ROOT}")
add_executable(thpu-ltx-matrix-test "${THPU_ROOT}/matrix_test.cpp")
target_link_libraries(thpu-ltx-matrix-test PRIVATE stable-diffusion ggml ggml-cpu Threads::Threads)
target_include_directories(thpu-ltx-matrix-test PRIVATE "${THPU_ROOT}")
'''
    current=(tree/'CMakeLists.txt').read_text(encoding='utf-8')
    if current not in (original_cmake,original_cmake+extension):raise ValueError('Unrecognized local CMake changes')
    (tree/'CMakeLists.txt').write_text(original_cmake+extension,encoding='utf-8')
    run('cmake','-S',str(tree),'-B',str(build),'-G','Ninja','-DTHPU_ROOT='+str(ROOT),'-DSD_BUILD_EXAMPLES=OFF','-DSD_BUILD_SHARED_LIBS=ON','-DSD_BUILD_SHARED_GGML_LIB=ON','-DSD_WEBP=OFF','-DSD_WEBM=OFF','-DGGML_NATIVE=ON','-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON','-DCMAKE_BUILD_TYPE=Release')
    run('cmake','--build',str(build),'--parallel',str(a.jobs),'--target','thpu-ltx-worker','thpu-ltx-matrix-test')
    files={p.name:sha(p) for p in (build/'bin').iterdir() if p.is_file() and not p.is_symlink()}
    report={'upstream_commit':UPSTREAM,'ggml_commit':GGML,'source_sha256':{p.name:sha(p) for p in ROOT.iterdir() if p.is_file()},'matrix_core_sha256':sha(build/'matrix_core.hpp'),
            'fabric180_sha256':sha(ROOT.parent/'fabric180/fabric180.hpp'),'files':files}
    (build/'build.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('BUILT',build/'bin/thpu-ltx-worker',flush=True)
if __name__=='__main__':main()
