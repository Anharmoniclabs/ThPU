"""Paired native ThPU benchmarks. No GPU claims; untouched math and scheduler."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,json,random,time,statistics,platform,subprocess,hashlib
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_info,threadpool_limits
from native_checks import bind,Plan,edits_for,rel

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,default=7721);args=ap.parse_args()
    root=Path(__file__).resolve().parent
    protocol={'cases':[[17,1,0],[64,32,0],[480,270,0],[1024,288,0],[4096,144,0],[65536,1,0],[65,257,1],[480,270,4],[1024,288,12]],'repetitions':5,'calls_per_repetition':11,'warmups':5,'workers':3,'timing':'Full warmed C ABI submission including scheduling/completion, Python/ctypes crossing and receipt allocation; preallocated inputs/outputs; excludes plan creation/loading. Cold create+first apply measured separately. Randomized method order. Synthetic real-valued operator fixtures; not a full application run.','quality_gate':'relative L2 <=1e-10 vs original, bitwise legacy regression unchanged; separate independent dense-oracle suite','cuda':False}
    protocol_path=root/'evidence/benchmark_protocol.json'
    if not protocol_path.exists():protocol_path.write_text(json.dumps(protocol,indent=2))
    else:assert json.loads(protocol_path.read_text())==protocol
    old=bind(root/'build/base/libthpu_test.so');new=bind(root/'build/patched/libthpu_test.so')
    rnd=random.Random(args.seed);rng=np.random.default_rng(44832);cases=[]
    for n,b,k in protocol['cases']:
        c=.65**np.arange(n,dtype=float);r=c.copy()
        # Include asymmetric Toeplitz operation; edit solves retain symmetric G.
        if k==0:r=.45**np.arange(n,dtype=float)
        x=np.ascontiguousarray(rng.normal(size=(b,n)));off,edges=edits_for(n,b,k)
        plans={};cold={};outs={name:np.empty_like(x) for name in ['base','patched_legacy','real_fft']}
        try:
            for name,lib,real in [('base',old,False),('patched_legacy',new,False),('real_fft',new,True)]:
                start=time.perf_counter_ns();p=Plan(lib,c,r,3,real);_,receipt,_=p.run(x,off,edges,out=outs[name]);cold[name]=(time.perf_counter_ns()-start)/1e6;plans[name]=p
            for _ in range(protocol['warmups']):
                order=list(plans);rnd.shuffle(order)
                for name in order:plans[name].run(x,off,edges,out=outs[name])
            assert np.array_equal(outs['base'].view(np.uint64),outs['patched_legacy'].view(np.uint64))
            error=rel(outs['real_fft'],outs['base']);assert error<=1e-10
            timings={name:[] for name in plans};receipts={};orders=[]
            for repeat in range(protocol['repetitions']):
                samples={name:[] for name in plans}
                for _ in range(protocol['calls_per_repetition']):
                    order=list(plans);rnd.shuffle(order);orders.append(order)
                    for name in order:
                        start=time.perf_counter_ns();_,rec,_=plans[name].run(x,off,edges,out=outs[name]);elapsed=(time.perf_counter_ns()-start)/1e6
                        samples[name].append(elapsed)
                        receipts[name]={'calls':rec.calls,'preparations':rec.preparations,'active_owners':rec.active,'published_groups':rec.groups,'serial':rec.serial,'factor_reuses':rec.factor_reuses,'avx2_elements':rec.avx2_elements}
                for name in plans:timings[name].append(samples[name])
            med={name:statistics.median([statistics.median(a) for a in v]) for name,v in timings.items()}
            memory={name:plans[name].memory() for name in ['patched_legacy','real_fft']}
            entry={'n':n,'batch':b,'edits_per_rhs':k,'median_ms':med,'real_speedup_vs_original':med['base']/med['real_fft'],'real_speedup_vs_patched_legacy':med['patched_legacy']/med['real_fft'],'cold_create_first_apply_ms':cold,'tracked_owned_array_bytes':memory,'relative_l2':error,'legacy_bitwise_unchanged':True,'receipts':receipts,'raw_ms':timings,'orders':orders}
            cases.append(entry);print(json.dumps({k:entry[k] for k in ['n','batch','edits_per_rhs','median_ms','real_speedup_vs_original','tracked_owned_array_bytes','relative_l2']}),flush=True)
        finally:
            for p in plans.values():p.close()
    cpu=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),'unknown')
    report={'environment':{'platform':platform.platform(),'cpu':cpu,'logical_cpus_visible':os.cpu_count(),'affinity':sorted(os.sched_getaffinity(0)),'numpy':np.__version__,'threadpools':threadpool_info(),'gpu_execution':False,'execution_origin':os.environ.get('THPU_BENCHMARK_ORIGIN','unspecified_local'),'user_machine':False if os.environ.get('THPU_BENCHMARK_ORIGIN')=='assistant_hosted_cpu' else None},'protocol':protocol,'seed':args.seed,'provenance':{'base_commit':'100aefa0a61e953a6877114b4ac97db2e1765ba7','base_library_sha256':digest(root/'build/base/libthpu_test.so'),'patched_library_sha256':digest(root/'build/patched/libthpu_test.so')},'cases':cases}
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
