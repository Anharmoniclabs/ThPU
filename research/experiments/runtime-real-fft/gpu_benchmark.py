"""Physical CUDA comparators for the SAME real Toeplitz operation.

This is NOT a CUDA port of Fabric180, a tile-ISA benchmark, or full inference.
CUDA is mandatory unless --self-test-cpu is explicitly requested. No fallback.
"""
from pathlib import Path
import argparse,json,time,statistics,random,platform,sys
import numpy as np
import torch
from scipy.linalg import toeplitz

def error(y,ref):
    a=np.asarray(y,dtype=np.float64);b=np.asarray(ref,dtype=np.float64)
    den=max(float(np.linalg.norm(b)),np.finfo(float).tiny)
    row=np.linalg.norm(a-b,axis=1)/np.maximum(np.linalg.norm(b,axis=1),np.finfo(float).tiny)
    return dict(relative_l2=float(np.linalg.norm(a-b)/den),worst_row_relative_l2=float(row.max()))

def make_ops(c,r,x,device,dtype):
    n=len(c);tc=torch.tensor(c,device=device,dtype=dtype);tr=torch.tensor(r,device=device,dtype=dtype)
    kernel=torch.cat([tc,torch.zeros(1,device=device,dtype=dtype),tr[1:].flip(0)])
    hs=torch.fft.rfft(kernel);hc=torch.fft.fft(kernel)
    # Dense control is the same Toeplitz matrix, not unrelated learned weights.
    dense=torch.tensor(toeplitz(c,r).T.copy(),device=device,dtype=dtype)
    def rf(v):return torch.fft.irfft(torch.fft.rfft(v,n=2*n,dim=-1)*hs,n=2*n,dim=-1)[...,:n]
    def cf(v):return torch.fft.ifft(torch.fft.fft(v,n=2*n,dim=-1)*hc,n=2*n,dim=-1).real[...,:n]
    def mm(v):return v@dense
    return {'prepared_real_fft':rf,'prepared_complex_fft':cf,'dense_same_operator':mm}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--self-test-cpu',action='store_true');args=ap.parse_args()
    if args.out.exists():raise FileExistsError('Use a new result path: '+str(args.out))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    available=torch.cuda.is_available()
    report={'scope':__doc__,'platform':platform.platform(),'torch':torch.__version__,'torch_cuda':torch.version.cuda,'cuda_available':available,'gpu_execution':False,'results':[]}
    if not args.self_test_cpu and not available:
        report.update(status='NOT_RUN_NO_CUDA',reason='No accessible CUDA device. No CPU fallback and no fabricated GPU timing.')
        args.out.write_text(json.dumps(report,indent=2));print(report['reason']);return 2
    device=torch.device('cpu' if args.self_test_cpu else 'cuda')
    if device.type=='cuda':
        props=torch.cuda.get_device_properties(device)
        report.update(device_name=props.name,compute_capability=[props.major,props.minor],total_vram_bytes=props.total_memory)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.cuda.synchronize()
    torch.set_num_threads(1)
    rng=np.random.default_rng(55914);rnd=random.Random(882)
    shapes=[(17,3),(64,8)] if args.self_test_cpu else [(256,1),(1024,64),(4096,144)]
    try:
      for dtype in [torch.float32,torch.float64]:
       for n,batch in shapes:
        c=.65**np.arange(n);r=.45**np.arange(n);x=rng.normal(size=(batch,n));ref=x@toeplitz(c,r).T
        cpu=torch.tensor(x,dtype=dtype)
        if device.type=='cuda':cpu=cpu.pin_memory()
        v=cpu.to(device);ops=make_ops(c,r,x,device,dtype)
        tol=1e-5 if dtype==torch.float32 else 1e-10
        for name,op in ops.items():
            metrics=error(op(v).detach().cpu().numpy(),ref)
            if max(metrics.values())>tol:raise AssertionError((str(dtype),n,name,metrics))
        entry={'n':n,'batch':batch,'dtype':str(dtype),'tolerance':tol,'quality':{name:error(op(v).detach().cpu().numpy(),ref) for name,op in ops.items()}}
        if args.self_test_cpu:
            entry['timing']='not measured; CPU algebra check only'
        else:
            for op in ops.values():
                for _ in range(5):op(v)
            torch.cuda.synchronize()
            records={scope:{name:[] for name in ops} for scope in ['resident_event_ms','resident_synced_wall_ms','host_roundtrip_wall_ms']}
            for rep in range(5):
                current={scope:{name:[] for name in ops} for scope in records}
                for _ in range(11):
                    names=list(ops);rnd.shuffle(names)
                    for name in names:
                        op=ops[name]
                        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                        torch.cuda.synchronize();t=time.perf_counter_ns();start.record();y=op(v);end.record();end.synchronize()
                        current['resident_synced_wall_ms'][name].append((time.perf_counter_ns()-t)/1e6)
                        current['resident_event_ms'][name].append(start.elapsed_time(end))
                        del y
                    rnd.shuffle(names)
                    for name in names:
                        torch.cuda.synchronize();t=time.perf_counter_ns()
                        y=ops[name](cpu.to(device,non_blocking=True)).cpu()
                        torch.cuda.synchronize()
                        current['host_roundtrip_wall_ms'][name].append((time.perf_counter_ns()-t)/1e6)
                        del y
                for scope in records:
                    for name in ops:records[scope][name].append(current[scope][name])
            entry['raw_ms']=records
            entry['medians_ms']={scope:{name:statistics.median(statistics.median(rep) for rep in vals) for name,vals in methods.items()} for scope,methods in records.items()}
            # Other comparison modes are resident too: report only incremental
            # workspace allocation, never label it total device memory savings.
            mem={}
            for name,op in ops.items():
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                before=torch.cuda.memory_allocated();y=op(v);torch.cuda.synchronize()
                mem[name]={'incremental_peak_allocated_bytes':torch.cuda.max_memory_allocated()-before,'baseline_allocated_bytes':before}
                del y
            entry['incremental_workspace_only']=mem
            entry['payload_bytes']={'dense_operator':n*n*torch.tensor([],dtype=dtype).element_size(),'real_spectrum':(n+1)*2*torch.tensor([],dtype=dtype).element_size(),'complex_spectrum':2*n*2*torch.tensor([],dtype=dtype).element_size()}
        report['results'].append(entry)
        print(json.dumps({k:entry[k] for k in ['n','batch','dtype','quality']}),flush=True)
        del ops,v,cpu
        if device.type=='cuda':torch.cuda.empty_cache()
      report.update(status='PASS_CPU_HARNESS_ONLY' if args.self_test_cpu else 'PASS_CUDA_COMPARATORS',gpu_execution=device.type=='cuda',protocol='5 warmups, 5x11 shuffled requests; median of repetition medians. Setup/loading excluded. Resident and transfer-inclusive clocks separate. All methods retain their inputs; incremental workspace is not total VRAM. No edits/Green-Gram GPU port.')
      args.out.write_text(json.dumps(report,indent=2,allow_nan=False));return 0
    except Exception as e:
      report.update(status='FAILED',reason=type(e).__name__+': '+str(e),gpu_execution=device.type=='cuda')
      args.out.write_text(json.dumps(report,indent=2,allow_nan=False));raise
if __name__=='__main__':sys.exit(main())
