"""Verify engine measurements, actual output files, attribution and archive.

Standard library only. No model loading, inference or daemon restart.
"""
import hashlib
import json
import math
from pathlib import Path
import statistics
import tarfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(name):return json.loads((HERE/name).read_text(encoding='utf-8'))
def errors(a,b):
    aa=[complex(*x) for x in a];bb=[complex(*x) for x in b]
    return math.sqrt(sum(abs(x-y)**2 for x,y in zip(aa,bb))/sum(abs(x)**2 for x in bb)),max(abs(x-y) for x,y in zip(aa,bb))

def main():
    for line in (HERE/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split('  ',1);assert sha(HERE/name)==expected,name
    for name,expected in read('source-sha256.json').items():assert sha(ROOT/name)==expected,name
    vendor=ROOT/'research/applications/thpu-runtime/compute/rft/vendor';manifest=json.loads((vendor/'manifest.json').read_text())
    assert manifest['commit']=='09ad18e9081bac7223184c5256a9e70ca68bf16e'
    for name,expected in manifest['files'].items():assert sha(vendor/name)==expected,name
    bench=read('final-benchmark/benchmark.json');assert bench['threads']==1 and bench['trials_each']==31 and bench['primary_size']==1024
    assert bench['sizes_preselected']==[64,256,512,1024]
    for case in bench['cases']:
        assert len(case['trials'])==31 and case['forward_relative_l2_max']<1e-6
        assert case['stats_after']['preparations']==1 and case['stats_after']['fallbacks']==0
        assert case['stats_after']['gram_calls']>case['stats_before']['gram_calls']
        for mode in ('original','thpu-gram','thpu'):
            for kind in ('engine_us','caller_us'):
                assert statistics.median(t[mode][kind] for t in case['trials'])==case['medians'][mode][kind]
            assert all(t['roundtrip_max_abs_err']<1e-6 for t in case['roundtrip_trials'][mode])
        a=read(f"final-benchmark/thpu-{case['n']}-coefficients.json");b=read(f"final-benchmark/original-{case['n']}-coefficients.json")
        assert len(a)==len(b)==case['n'] and errors(a,b)[0]<1e-6
    assert bench['fault_error']['relative_l2']>1e-4 and bench['fallbacks']==0
    installed=[]
    for name in ('installed-first','installed-second','installed-repeat'):
        r=read(name+'/result.json');data=read(name+'/coefficients.json')
        assert r['backend']=='thpu_cpu_toeplitz_fftw' and r['operation']=='canonical_rft_forward'
        assert r['input_sha256']==sha(HERE/'input-1024.json')
        assert r['coefficients_sha256']==sha(HERE/name/'coefficients.json') and len(data)==1024
        assert r['stats_after']['preparations']==1 and r['stats_after']['fallbacks']==0
        assert r['gram_calls_this_request']==116 and not r['tile_instructions_executed']
        assert errors(data,read('final-benchmark/original-1024-coefficients.json'))[0]<1e-6
        installed.append(r)
    assert len({r['pid'] for r in installed})==len({r['coefficients_sha256'] for r in installed})==1
    assert installed[1]['stats_before']['gram_calls']==installed[0]['stats_after']['gram_calls']
    profiles=read('model-profiles.json')['profiles'];assert len(profiles)==3
    for row in profiles:
        assert row['exact_toeplitz_rejected'] and row['diagonal_mismatches']>0
        assert row['counterexample']['row0_value']!=row['counterexample']['row1_value']
        assert not row['weights_modified'] and not row['toeplitz_enabled']
        assert len(row['trials_ms'])==31 and statistics.median(row['trials_ms'])==row['native_median_ms']
    release=read('release.json');archive=ROOT/'research/distributions/rft-native-runtime'/release['archive'];assert sha(archive)==release['sha256']
    runtime=read('runtime.json')
    with tarfile.open(archive) as package:
        assert json.load(package.extractfile('runtime.json'))==runtime
        for name,expected in runtime['files'].items():assert hashlib.sha256(package.extractfile(name).read()).hexdigest()==expected,name
    observer=read('process-observer.json')
    assert observer['pid']==installed[0]['pid'] and observer['library_sha256']==runtime['files']['libthpu_compute.so']
    assert observer['executable_sha256']==runtime['files']['thpu/rftmwd']
    deployed=read('deployment.json');assert deployed['studio_processes_unchanged'] and deployed['runtime_hashes_verified']
    case=bench['cases'][-1]
    print(json.dumps({'passed':True,'caller_speedup':case['medians']['original']['caller_us']/case['medians']['thpu']['caller_us'],
        'forward_relative_l2_max':case['forward_relative_l2_max'],'forward_max_abs':case['forward_max_abs'],
        'installed_gram_calls_per_request':116,'spectrum_preparations':1,'model_projection_substitutions':0}))

if __name__=='__main__':main()
