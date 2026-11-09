"""Build isolated old/new native ThPU libraries and rerun the checked benchmark.

Run from this package or from a ThPU checkout. No production library is installed.
--cuda additionally requires and measures a physical CUDA device; no fallback.
"""
from pathlib import Path
import argparse,ctypes.util,hashlib,json,os,platform,shutil,subprocess,sys
BASE='100aefa0a61e953a6877114b4ac97db2e1765ba7'
PREFIX='research/applications/thpu-runtime/'
FILES=['compute/thpu_compute.h','compute/thpu_compute.cpp','fabric180/structured.h','fabric180/structured.cpp','fabric180/fabric180.hpp','fabric180/test_fabric.cpp','fabric180/green_update_x86_64.S']
EXPECTED={'compute/thpu_compute.h':'ae33213324cc2403114b5af2ba0ac75b99d3e057','compute/thpu_compute.cpp':'d6b958503b36e6cda54877fe3a3066102de455e2','fabric180/structured.h':'47624a75a50f1b6cd68e9a8120b55e64956188a6','fabric180/structured.cpp':'23e78690b7fc207b9db600072d09605939b01e30','fabric180/fabric180.hpp':'2e40fcd26376dc431f4b18008ad90558874b4d1a','fabric180/test_fabric.cpp':'b827e449b9a7c966987b43780cd0c12414d1eede','fabric180/green_update_x86_64.S':'aa88528a46926552acb196c45c681e1edd66d4e2'}
def execute(cmd,env,log):
    print('+',' '.join(map(str,cmd)),flush=True)
    result=subprocess.run(list(map(str,cmd)),env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    log.write(result.stdout);log.flush();print(result.stdout,flush=True)
    if result.returncode:raise RuntimeError(f'Command failed ({result.returncode}); see {log.name}')
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--repo',type=Path);ap.add_argument('--cuda',action='store_true');ap.add_argument('--origin',default='unspecified_local');args=ap.parse_args()
    here=Path(__file__).resolve().parent;out=args.out.resolve()
    if out.exists():raise FileExistsError('Use a new output directory: '+str(out))
    if platform.system()!='Linux':raise RuntimeError('Run in Linux, WSL2, Codespace, or Colab; no native Windows build is claimed.')
    if not shutil.which('g++'):raise RuntimeError('Install a C++17 compiler (g++).')
    if not ctypes.util.find_library('fftw3'):raise RuntimeError('Install the double-precision FFTW runtime/development package (libfftw3-dev on Ubuntu).')
    if args.cuda:
        import torch
        if not torch.cuda.is_available():raise RuntimeError('--cuda requires an accessible CUDA GPU; there is no CPU fallback.')
    repo=args.repo.resolve() if args.repo else here.parents[2]
    packaged=(here/'base').is_dir() and (here/'patched').is_dir()
    out.mkdir(parents=True);(out/'evidence').mkdir()
    provenance={}
    for file in FILES:
        path=PREFIX+file
        old=(here/'base'/path).read_bytes() if packaged else subprocess.check_output(['git','-C',str(repo),'show',BASE+':'+path])
        digest=hashlib.sha1(b'blob '+str(len(old)).encode()+b'\0'+old).hexdigest()
        if digest!=EXPECTED[file]:raise RuntimeError('Original-source hash mismatch: '+path)
        new=(here/'patched'/path).read_bytes() if packaged else (repo/path).read_bytes()
        for tag,data in [('base',old),('patched',new)]:
            dest=out/tag/path;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
        provenance[path]={'original_git_blob':digest,'candidate_sha256':hashlib.sha256(new).hexdigest()}
    for name in ['native_checks.py','benchmark_native.py','gpu_benchmark.py']:
        shutil.copy2(here/name,out/name)
    # Prefer the system header; the packaged fallback contains only the public
    # declarations used here. Both still link to the real system FFTW library.
    extra=[]
    probe=subprocess.run(['g++','-x','c++','-E','-include','fftw3.h','-'],input='',text=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    header_mode='system fftw3.h'
    if probe.returncode:
        if not (here/'support/fftw3.h').exists():raise RuntimeError('Install libfftw3-dev; fftw3.h is missing.')
        shutil.copytree(here/'support',out/'support');extra=['-I',str(out/'support')];header_mode='packaged narrow ABI declarations; real system FFTW linked'
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1');env.pop('THPU_TEST_GRAM_SCALE',None);env['THPU_BENCHMARK_ORIGIN']=args.origin
    with (out/'evidence/run.log').open('w') as log:
        for tag in ['base','patched']:
            src=out/tag/PREFIX;build=out/'build'/tag;build.mkdir(parents=True)
            flags=['-DTHPU_STRUCTURED_REAL_FFT'] if tag=='patched' else []
            execute(['g++','-std=c++17','-O2','-fPIC','-shared','-pthread','-ffp-contract=off','-DTHPU_GREEN_AVX2',*flags,*extra,src/'compute/thpu_compute.cpp',src/'fabric180/structured.cpp',src/'fabric180/green_update_x86_64.S','-Wl,-l:libfftw3.so.3','-o',build/'libthpu_test.so'],env,log)
            execute(['g++','-std=c++17','-O2','-pthread',src/'fabric180/test_fabric.cpp','-o',build/'test_fabric'],env,log)
            execute([build/'test_fabric'],env,log)
        execute([sys.executable,out/'native_checks.py'],env,log)
        execute([sys.executable,out/'benchmark_native.py','--out',out/'evidence/primary.json','--seed','7721'],env,log)
        execute([sys.executable,out/'benchmark_native.py','--out',out/'evidence/confirmation.json','--seed','7777'],env,log)
        if args.cuda:execute([sys.executable,out/'gpu_benchmark.py','--out',out/'evidence/cuda.json'],env,log)
    (out/'evidence/provenance.json').write_text(json.dumps({'base_commit':BASE,'source':provenance,'fftw_header_mode':header_mode,'physical_cuda_requested':args.cuda,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
    print('PASS. Evidence:',out/'evidence','No installed runtime was overwritten.')
if __name__=='__main__':main()
