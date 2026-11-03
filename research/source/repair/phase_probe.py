"""Isolate where CPU RoPE first affects outputs. Use the previous wheel unchanged."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from contextlib import closing

import numpy as np
from llm_run import (PROMPTS, DEFAULT_SHA, sha256, selected_device_env, atomic_json,
                     placement, loaded_binaries, validate_trace)
from ggml_hook.check_trace import summarize

POLICIES=("native","prefill_only","decode_only","all")
def use_host(policy,phase):
    return policy=="all" or (policy=="prefill_only" and phase=="prefill") or (policy=="decode_only" and phase=="decode")

def compare_rows(reference,candidate,token):
    a=np.asarray(reference,dtype=np.float64);b=np.asarray(candidate,dtype=np.float64)
    if a.ndim!=1 or a.shape!=b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Invalid logit vectors")
    def log_probs(x):
        x=x-x.max()
        return x-np.log(np.exp(x).sum())
    p,q=log_probs(a),log_probs(b)
    rel=float(np.linalg.norm(b-a)/max(np.linalg.norm(a),1e-30))
    nll=None if token is None else float(abs(p[token]-q[token]))
    top=bool(a.argmax()==b.argmax())
    return dict(relative_l2=rel,max_absolute=float(np.max(np.abs(b-a))),
                kl_native_to_candidate=float(np.sum(np.exp(p)*(p-q))),target_nll_difference=nll,
                same_top1=top,passed=top and rel<=1e-3 and (nll is None or nll<=.02))

def worker(args):
    import llama_cpp as lc
    if lc.__version__!="0.3.36": raise RuntimeError("Expected the 0.3.36 binding")
    lc.llama_backend_init()
    if not lc.llama_supports_gpu_offload(): raise RuntimeError("GPU required")
    folder=Path(args.out);path=folder/(args.worker+".jsonl");path.unlink(missing_ok=True)
    os.environ["THPU_HOOK_TRACE"]=str(path.resolve())
    os.environ["THPU_HOOK_VALIDATE"]="1"
    os.environ["THPU_HOOK_MODE"]="off"
    rows=[]; logits=[]; native_libs=loaded_binaries()
    with closing(lc.Llama(model_path=str(args.model),n_gpu_layers=-1,offload_kqv=True,
            op_offload=True,type_k=1,type_v=1,n_ctx=512,n_batch=64,n_ubatch=64,
            n_threads=4,n_threads_batch=4,seed=37,flash_attn=False,use_mmap=True,
            use_mlock=False,logits_all=False,verbose=True)) as m:
        if not 6_000_000_000<=lc.llama_model_n_params(m.model)<8_000_000_000: raise ValueError("Unexpected model")
        def step(tokens,phase,label,history,target):
            want=use_host(args.worker,phase)
            os.environ["THPU_HOOK_MODE"]="on" if want else "off"
            before=path.stat().st_size if path.exists() else 0
            m.eval(tokens)
            ptr=lc.llama_get_logits_ith(m._ctx.ctx,-1)
            if not ptr: raise RuntimeError("No logit row")
            logits.append(np.ctypeslib.as_array(ptr,shape=(m.n_vocab(),)).copy())
            records=[]
            if path.exists():
                with path.open("rb") as f:
                    f.seek(before);records=[json.loads(line) for line in f if line.strip()]
            if bool(records)!=want or any(r["pid"]!=os.getpid() or not r["native_checked"] for r in records):
                raise ValueError("Actual dispatch does not match scheduled phase")
            rows.append(dict(label=label,history=history.copy(),phase=phase,target=target,calls=len(records)))
        for label,prompt,continuation in PROMPTS:
            ids=list(m.tokenize(prompt.encode(),add_bos=True,special=False))
            forced=list(m.tokenize(continuation.encode(),add_bos=False,special=False))[:6]
            if not forced or len(ids)+len(forced)>512: raise ValueError("Unexpected prompt")
            # First prompt: independent fresh prefixes locate the first affected context length.
            if label==PROMPTS[0][0]:
                for count in range(1,len(ids)+1):
                    m.reset()
                    step(ids[:count],"prefill",f"prefix/{count}",ids[:count],ids[count] if count<len(ids) else forced[0])
            m.reset(); history=ids[:]
            step(ids,"prefill",f"{label}/0",history,forced[0])
            for i in range(1,len(forced)):
                history.append(forced[i-1])
                step([forced[i-1]],"decode",f"{label}/{i}",history,forced[i])
    trace=summarize(path,os.getpid(),verified=True) if args.worker!="native" else validate_trace(path,"stock",os.getpid())
    np.save(folder/(args.worker+".npy"),np.stack(logits),allow_pickle=False)
    atomic_json(folder/(args.worker+".json"),dict(rows=rows,binaries=native_libs,trace=trace))

def run(args):
    if sha256(args.model)!=DEFAULT_SHA:raise ValueError("Unexpected GGUF file")
    folder=Path(args.out).resolve();folder.mkdir(parents=True,exist_ok=True)
    env=selected_device_env();env.update(GGML_CUDA_DISABLE_FUSION="1",GGML_CUDA_DISABLE_GRAPHS="1")
    report=dict(checkpoint_sha256=DEFAULT_SHA,status="running",variants={})
    path=folder/"phase_report.json"; atomic_json(path,report)
    files={};refs={}
    try:
        for mode in POLICIES:
            cmd=[sys.executable,__file__,"--worker",mode,"--model",str(args.model),"--out",str(folder)]
            proc=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=900)
            (folder/(mode+".log")).write_text(proc.stderr+proc.stdout)
            if proc.returncode: raise RuntimeError(f"{mode} failed; see {mode}.log")
            place=placement(proc.stderr,-1)
            data=json.loads((folder/(mode+".json")).read_text())
            files[mode]=np.load(folder/(mode+".npy"),allow_pickle=False)
            refs[mode]=data
            baseline=refs['native']
            if data["binaries"]!=baseline["binaries"]: raise ValueError("Binary mismatch")
            if len(data["rows"])!=len(baseline["rows"]) or files[mode].shape!=files["native"].shape: raise ValueError("row mismatch")
            measured=[]
            for i,(r,s) in enumerate(zip(data["rows"],baseline["rows"])):
                if any(r[k]!=s[k] for k in ("history","phase","target","label")): raise ValueError("input mismatch")
                measured.append({**r,**compare_rows(files["native"][i],files[mode][i],r["target"])})
            report["variants"][mode]=dict(placement=place,trace=data["trace"],rows=measured,
                first_failed_prefix=next((r['label'] for r in measured if r['label'].startswith("prefix/") and not r['passed']),None),
                failed_teacher_positions=[r['label'] for r in measured if not r['label'].startswith("prefix/") and not r['passed']])
            atomic_json(path,report)
        report["status"]="complete"
    except Exception as e:
        report.update(status="incomplete",error=str(e));raise
    finally:atomic_json(path,report)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True);p.add_argument("--out",required=True)
    p.add_argument("--worker",choices=POLICIES)
    a=p.parse_args()
    if a.worker:worker(a)
    else:run(a)
