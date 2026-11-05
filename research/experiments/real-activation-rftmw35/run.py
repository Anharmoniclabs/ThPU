#!/usr/bin/env python3
"""Capture genuine Command-R 35B attention-K inputs; fit held-out RFTMW operator.

Uses existing ThPU pinned llama.cpp and canonical RFTMW. Does not alter model,
GGUF weights, inference kernels, or the 144-tile deployment. Offline operator
approximation only: no LLM weight replacement, no compression of full checkpoint.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np
from scipy.fft import dct

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
CANON=ROOT/'research/experiments/rftmw-canonical-35b'
MODEL_DEFAULT=ROOT/'thpu35_cache/c4ai-command-r-v01-Q2_K.gguf'
MODEL_BYTES=13_817_386_816
MODEL_SHA='7a1cc81d5f8cd99b11ed92ce1a70dfca257e81f8ace7b391f5a033b4c227a779'
# Separate texts: the test prompt is not used in feature ranking or fitting.
CAL_TEXT=(
    'A mathematical model has learned relationships between words, signs, quantities, and physical phenomena. '
    'In an experiment, measurements should remain independent of the hypothesis they are used to verify. '
    'Consider thermal motion, waves, electricity, geometry, abstract reasoning, numerical analysis, music, '
    'software engineering, database transactions, and the history of scientific discovery. '
    'An observation without a reference measurement can be suggestive but is not yet decisive. '
    'Experiments should reveal failures as readily as successes; conclusions should be bounded by evidence. '
    'The moon moves around Earth, and Earth moves around the sun. '
    'Light travels through space and interacts with matter in measurable ways. '
    'A polynomial expresses a relationship among variables and coefficients. '
    'Statistical models must be evaluated on unseen examples to measure generalization.'
)
TEST_TEXT=(
    'On a walk through a coastal city, a traveler photographs colorful buildings and watches clouds roll '
    'across the harbor. Later, they prepare dinner and explain to a friend how a camera sensor collects light. '
    'A map represents streets as a collection of paths, while a novel connects characters through events. '
    'An engineer checks a server log, records a failed benchmark, and designs a different experiment. '
    'A teacher asks students to compare a poem with a computer program and describe their differences. '
    'A patient learns that good evidence requires independent observations, sensible controls, '
    'and agreement between mathematical predictions and real measurements. '
    'Computational acceleration can change elapsed time without changing the problem being solved.'
)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as s:
        for b in iter(lambda:s.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def rel(y,p):
    y=np.asarray(y,dtype=np.float64);p=np.asarray(p,dtype=np.float64)
    return float(np.linalg.norm(y-p)/max(np.linalg.norm(y),1e-30))


def captured(path):
    """Read the exact append-only binary records written by the GGML callback."""
    data=path.read_bytes(); pos=0;frames=[]
    while pos<len(data):
        if data[pos:pos+8]!=b'THPUACT1':raise ValueError(f'Bad activation capture header at byte {pos}')
        pos+=8
        if len(data)-pos<8:raise ValueError('Truncated capture header')
        width,n=struct.unpack_from('<II',data,pos);pos+=8
        if width!=8192 or n<=0 or n>1024:raise ValueError('Unexpected activation dimensions')
        size=n*width*4
        if len(data)-pos<size:raise ValueError('Truncated activation payload')
        a=np.frombuffer(data,dtype='<f4',count=n*width,offset=pos).reshape(n,width).copy()
        if not np.isfinite(a).all():raise ValueError('Non-finite actual model activation')
        frames.append(a);pos+=size
    if not frames:raise RuntimeError('Capture file contains zero activation records')
    return np.concatenate(frames),len(frames)


def build_pinned(out,model):
    sys.path.insert(0,str(CANON))
    import run as canon
    libs=canon.find_pinned_lib(model,None)
    upstream=libs.parent.parent/'upstream'
    if not all(p.exists() for p in [upstream/'include/llama.h',upstream/'ggml/include/ggml.h',libs/'libllama.so']):
        raise FileNotFoundError(f'Original pinned llama.cpp build missing under {upstream}')
    common=['g++','-std=c++17','-O2','-ffp-contract=off','-fno-fast-math','-pthread',
            '-I'+str(upstream/'include'),'-I'+str(upstream/'ggml/include'),
            '-L'+str(libs),'-Wl,-rpath,'+str(libs)]
    binary=out/'prefill35'; shim=out/'capture_shim.so'
    subprocess.run([*common,str(HERE/'prefill35.cpp'),'-lllama','-ldl','-o',str(binary)],check=True)
    subprocess.run([*common,'-shared','-fPIC',str(HERE/'capture_shim.cpp'),
                    '-lggml-base','-ldl','-o',str(shim)],check=True)
    return binary,shim,libs,canon


def prefill(tag,binary,shim,model,textfile,out,cap,enabled=True,timeout=5400):
    score=out/(tag+'.logits.f32'); log=out/(tag+'.stderr.log'); activ=out/(tag+'.activations.f32')
    score.unlink(missing_ok=True);log.unlink(missing_ok=True);activ.unlink(missing_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',GGML_CUDA_VISIBLE_DEVICES='',
             OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
    env.pop('LD_PRELOAD',None);env.pop('THPU_ACT_CAPTURE_PATH',None)
    if enabled:
        env['LD_PRELOAD']=str(shim);env['THPU_ACT_CAPTURE_PATH']=str(activ)
    args=[str(binary),str(model),str(textfile),str(score),str(cap)]
    print(f'RUN {tag}: native CPU prefill, requested <= {cap} tokens, capture={enabled}',flush=True)
    start=time.monotonic()
    with log.open('wb') as sink:
        try:p=subprocess.run(args,env=env,stdout=subprocess.DEVNULL,stderr=sink,timeout=timeout)
        except subprocess.TimeoutExpired as ex:raise RuntimeError(f'{tag}: exceeded {timeout}s; inspect {log}') from ex
    raw=log.read_text(errors='replace')
    if p.returncode:raise RuntimeError(f'{tag}: model process failed ({p.returncode})\n{raw[-2400:]}')
    m=re.search(r'THPU_PREFILL tokens=(\d+) capture=(\d+) elapsed_s=([0-9.]+) prompt_toks_per_sec=([0-9.]+) peak_rss_kib=(\d+) top1=(\d+)',raw)
    if not m:raise RuntimeError(f'{tag}: prefill summary missing; {raw[-1600:]}')
    count,seen,elapsed,rate,rss,top=m.groups();count=int(count);seen=int(seen)
    if seen!=(count if enabled else 0):raise RuntimeError(f'{tag}: capture mismatch {seen} vs {count}')
    values=np.fromfile(score,dtype='<f4')
    if len(values)!=256000 or not np.isfinite(values).all():raise RuntimeError('Invalid real inference logits')
    receipt=dict(tag=tag,prompt_tokens=count,captured_tokens=seen,prefill_seconds=float(elapsed),
                 prompt_tokens_per_sec=float(rate),peak_rss_kib=int(rss),top1=int(top),
                 score_sha256=digest(score),model_process_wall_s=time.monotonic()-start,
                 capture_enabled=enabled,log=str(log),capture_file=str(activ) if enabled else None)
    if enabled:
        x,recs=captured(activ)
        if len(x)!=count:raise RuntimeError(f'{tag}: binary capture count mismatch {len(x)} != {count}')
        receipt['records']=recs;receipt['capture_bytes']=activ.stat().st_size
    print(f'PASS {tag}: {count} actual model token positions; {elapsed}s; {rate} prefill tok/s; top1={top}',flush=True)
    return receipt,values


def packet(name,C,idx,complex_mode):
    m,n=C.shape;k=len(idx);stride=4 if complex_mode else 2
    idx=np.asarray(idx,dtype='<u2')
    if complex_mode:
        raw=np.stack([np.asarray(C[:,idx].real),np.asarray(C[:,idx].imag)],axis=-1).astype('<f2')
    else:raw=np.asarray(C[:,idx],dtype='<f2')
    if not np.isfinite(raw).all():raise OverflowError('Fitted coefficient exceeds float16 range')
    blob=struct.pack('<4sHHII',b'TAC1',m,n,k,stride)+idx.tobytes()+raw.tobytes()
    j=np.frombuffer(blob,dtype='<u2',count=k,offset=16)
    q=np.frombuffer(blob,dtype='<f2',count=m*k*(2 if complex_mode else 1),offset=16+2*k)
    if complex_mode:
        a=q.reshape(m,k,2).astype(np.float64)
        out=a[:,:,0]+1j*a[:,:,1]
    else:out=q.reshape(m,k).astype(np.float64)
    return blob,j,out


def spectral_candidates(W,Xtrain,Xtest,base,canon,native):
    m,n=W.shape;Ytr=Xtrain@W.T;Yte=Xtest@W.T
    c_rft=canon.native_transform(native,'forward',W)
    ztrain_rft=canon.native_transform(native,'forward',Xtrain)
    ztest_rft=canon.native_transform(native,'forward',Xtest)
    specs={
       'canonical_rftmw':(c_rft,ztrain_rft,ztest_rft,True),
       'fft':(np.fft.fft(W,axis=1,norm='ortho'),np.fft.fft(Xtrain,axis=1,norm='ortho'),
              np.fft.fft(Xtest,axis=1,norm='ortho'),True),
       'dct':(dct(W,axis=1,norm='ortho'),dct(Xtrain,axis=1,norm='ortho'),
              dct(Xtest,axis=1,norm='ortho'),False),
    }
    results=[]
    for name,(C,Ztr,Zte,cx) in specs.items():
        full=(np.conj(Zte)@C.T).real if cx else Zte@C.T
        parity=rel(Yte,full)
        if parity>1e-6:raise AssertionError(f'{name} uncompressed reference mismatch {parity}')
        importance=np.sum(np.abs(C)**2,axis=0)*np.mean(np.abs(Ztr)**2,axis=0)
        order=np.argsort(-importance,kind='stable')
        for ratio in (1.0,.75,.5,.4):
            budget=int(base*ratio)
            # Enough samples to fit coefficients without exhausting all degrees of freedom.
            capacity=min(n,(budget-16)//(2+m*(4 if cx else 2)))
            sample_cap=max(1,len(Xtrain)//(4 if cx else 2))
            k=min(capacity,sample_cap)
            if k<1:continue
            idx=np.sort(order[:k])
            # Evaluate the ORIGINAL transformed weights as a truncation control.
            b,selected,original=packet(name,C,idx,cx)
            def infer(coeff,act):
                if cx:return (np.conj(act[:,selected])@coeff.T).real
                return act[:,selected]@coeff.T
            direct=infer(original,Zte)
            results.append(dict(transform=name,version='original_truncation',target_ratio=ratio,
                                payload_bytes=len(b),selected_coefficients=k,heldout_error=rel(Yte,direct)))
            # Fit only against independent calibration activations, never held-out labels.
            a=np.concatenate([Ztr[:,idx].real,Ztr[:,idx].imag],axis=1) if cx else Ztr[:,idx].real
            a=np.asarray(a,dtype=np.float64)
            gram=a.T@a
            ridge=float(1e-5*np.trace(gram)/max(gram.shape[0],1))
            coeff=np.linalg.solve(gram+ridge*np.eye(gram.shape[0]),a.T@Ytr)
            if cx:fit=(coeff[:k].T+1j*coeff[k:].T)
            else:fit=coeff.T
            tmp=np.zeros((m,n),dtype=complex if cx else float)
            tmp[:,idx]=fit
            b2,selected2,decoded=packet(name,tmp,idx,cx)
            assert np.array_equal(selected,selected2)
            fitted=infer(decoded,Zte)
            results.append(dict(transform=name,version='activation_fitted',target_ratio=ratio,
                                payload_bytes=len(b2),selected_coefficients=k,heldout_error=rel(Yte,fitted),
                                calibration_error=rel(Ytr,(a@coeff))))
    return results


def self_test():
    rng=np.random.default_rng(123)
    w=rng.normal(size=(8,32));x=rng.normal(size=(36,32))
    # Check packet reconstruction and direct projection, including fp16 rounding.
    c=np.fft.fft(w,axis=1,norm='ortho');z=np.fft.fft(x,axis=1,norm='ortho')
    idx=np.arange(32,dtype=np.uint16)
    blob,j,decoded=packet('fft',c,idx,True)
    assert len(blob)==16+2*32+8*32*4
    assert np.array_equal(j,idx)
    assert rel(x@w.T,(np.conj(z)@decoded.T).real)<0.001
    # Intentionally truncated binary file must fail.
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'capture'
        p.write_bytes(b'THPUACT1'+struct.pack('<II',8192,1)+b'bad')
        try:captured(p)
        except ValueError:pass
        else:raise AssertionError('Truncated capture unexpectedly accepted')
    print('PASS: serialized spectral FP16 packet, exact inner-product identity, capture format validation')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=MODEL_DEFAULT)
    p.add_argument('--out',type=Path,default=Path('/tmp/thpu35-real-activation-rftmw'))
    p.add_argument('--tokens',type=int,default=64,help='Max prefill tokens for calibration and holdout, 16..128')
    p.add_argument('--parity-tokens',type=int,default=8)
    p.add_argument('--timeout',type=int,default=5400,help='Max seconds per model process')
    p.add_argument('--row-start',type=int,default=128)
    p.add_argument('--col-start',type=int,default=0)
    p.add_argument('--rows',type=int,default=64)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--verify-model-sha',action='store_true')
    p.add_argument('--no-parity',action='store_true',help='Only for diagnosis; report not trusted for unmodified logits')
    args=p.parse_args()
    self_test()
    if args.self_test:return
    if not (16<=args.tokens<=128 and 4<=args.parity_tokens<=32 and 8<=args.rows<=256 and
            0<=args.row_start<=8192-args.rows and 0<=args.col_start<=8192-256 and
            args.col_start%256==0 and args.timeout>=30):p.error('Invalid bounds')
    model=args.model.resolve(strict=True)
    if model.stat().st_size!=MODEL_BYTES:raise ValueError('Wrong pinned GGUF file length')
    if args.verify_model_sha and digest(model)!=MODEL_SHA:raise ValueError('Model checksum differs from pinned checkpoint')
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    existing=list(out.iterdir())
    if any(e.name.endswith('.activations.f32') or e.name.endswith('.logits.f32') for e in existing):
        raise FileExistsError('Refusing to overwrite previous inference evidence; choose a new --out directory')
    report={'status':'running','checkpoint_bytes':MODEL_BYTES,'checkpoint_sha256_expected':MODEL_SHA,
            'checkpoint_sha256_verified':bool(args.verify_model_sha),'capture_tensor':'blk.0.attn_k.weight',
            'training_type':'activation-fitted spectral operator, NOT model fine-tuning',
            'model_inference':'native GGML CPU, original GGUF, pass-through capture only',
            'no_144_owner_credits':True,'runs':{},'results':[]}
    reportpath=out/'report.json'
    def save():reportpath.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    save()
    try:
        binary,shim,libs,canon=build_pinned(out,model)
        report['build']={'driver_sha256':digest(binary),'shim_sha256':digest(shim),'pinned_llama_sha256':digest(libs/'libllama.so')};save()
        native=canon.build_native(out)
        (out/'calibration.txt').write_text(CAL_TEXT,encoding='utf-8')
        (out/'holdout.txt').write_text(TEST_TEXT,encoding='utf-8')
        if not args.no_parity:
            plain,original=prefill('control',binary,shim,model,out/'calibration.txt',out,args.parity_tokens,False,args.timeout)
            report['runs']['control']=plain;save()
            probe,passing=prefill('control_captured',binary,shim,model,out/'calibration.txt',out,args.parity_tokens,True,args.timeout)
            report['runs']['control_captured']=probe
            r=rel(original,passing)
            report['capture_logit_control']={'relative_l2':r,'bitwise_equal':bool(np.array_equal(original,passing)),
                                             'top1_equal':bool(np.argmax(original)==np.argmax(passing))}
            if r>1e-5 or not report['capture_logit_control']['top1_equal']:
                raise AssertionError('Capture materially changed the unmodified model logits')
            print('PASS: native CPU versus capture-only logits rel-L2',r,flush=True);save()
        train_receipt,_=prefill('calibration',binary,shim,model,out/'calibration.txt',out,args.tokens,True,args.timeout)
        report['runs']['calibration']=train_receipt;save()
        hold_receipt,_=prefill('holdout',binary,shim,model,out/'holdout.txt',out,args.tokens,True,args.timeout)
        report['runs']['holdout']=hold_receipt;save()
        Xtrain,_=captured(out/'calibration.activations.f32');Xtest,_=captured(out/'holdout.activations.f32')
        if len(Xtrain)<16 or len(Xtest)<12:raise AssertionError('Insufficient independent captured token positions')
        Xtrain=np.asarray(Xtrain[:,args.col_start:args.col_start+256],dtype=np.float64)
        Xtest=np.asarray(Xtest[:,args.col_start:args.col_start+256],dtype=np.float64)
        if np.linalg.norm(Xtrain)==0 or np.linalg.norm(Xtest)==0:raise AssertionError('All-zero capture')
        meta=canon.read_gguf(model)
        t=next((z for z in meta['tensors'] if z['name']=='blk.0.attn_k.weight'),None)
        if t is None or t['dims'][:2]!=[8192,8192]:raise AssertionError('Original Q2_K attention-K matrix missing')
        decoder=canon.init_decoder(canon.build_decoder(libs,out))
        W=np.empty((args.rows,256),dtype=np.float64)
        with model.open('rb') as f:
            for j in range(args.rows):
                arr,_=canon.dequant_row(f,meta['data_start'],t,args.row_start+j,decoder)
                W[j]=arr[args.col_start:args.col_start+256]
        fullbytes=decoder.thpu_ggml_row_bytes(t['type'],8192)
        base=int(fullbytes*args.rows*256//8192)
        if base<=0 or fullbytes<=0:raise AssertionError('Invalid actual packed GGUF storage budget')
        results=spectral_candidates(W,Xtrain,Xtest,base,canon,native)
        report.update(status='completed',activation_shape_train=list(Xtrain.shape),activation_shape_test=list(Xtest.shape),
                      tensor_shape=t['dims'],tensor_type=t['type'],rows=args.rows,row_start=args.row_start,
                      col_start=args.col_start,packed_patch_baseline_bytes=base,
                      native_rftmw_sha256=digest(native),results=results,
                      scope='Real model activation, held-out prompt, local 256-column patch only; model unmodified')
        save()
        print('\n=== ACTUAL HELD-OUT COMMAND-R 35B ACTIVATION RESULTS ===')
        for ratio in (1.0,.75,.5,.4):
            rows=sorted((v for v in results if v['target_ratio']==ratio),key=lambda v:v['heldout_error'])
            print(f'\nBudget <= {ratio:.0%} of original GGUF patch ({int(base*ratio)} bytes)')
            for row in rows:
                print(f"{row['transform']:16} {row['version']:19} error={row['heldout_error']:.3%} encoded_bytes={row['payload_bytes']} k={row['selected_coefficients']}")
        print('\nSAVED',reportpath,flush=True)
        print('NO proof of full-model compression, logit parity with compressed operators, or 144-tile acceleration.',flush=True)
    except Exception as exc:
        report.update(status='error',error=str(exc));save();raise

if __name__=='__main__':main()
