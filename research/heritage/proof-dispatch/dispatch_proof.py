#!/usr/bin/env python3
"""AnharmonicLabs WARP: honest held-out structural-dispatch experiment.
Uses exact same complex shifted torus Laplacian and RHS for both methods.
Calibration optimizes measured setup + one batch of four RHS, on other seeds.
Timing is one-thread CPU; no GPU comparison. No threshold is trained on test seeds.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import sys,csv,json,time,platform, argparse
from pathlib import Path
from statistics import median
import numpy as np
from scipy import __version__ as scipy_version
from scipy.sparse.linalg import splu
sys.path.insert(0,'/mnt/data/torus_lab')
from warp_torus_defects import edits,sparse_operator
from warp_green_implicit import implicit_green_solver

def sample(side,k,seed,rhs_count):
    er,br,_ = map(np.random.default_rng,np.random.SeedSequence(seed).spawn(3))
    e=edits(side,k,er)
    b=br.normal(size=(side*side,rhs_count))+1j*br.normal(size=(side*side,rhs_count))
    return e,b

def run_one(side,k,seed,rhs_count=4,repeats=3):
    edges,b=sample(side,k,seed,rhs_count)
    def setup_green():return implicit_green_solver(side,0.5,edges)
    def setup_lu():return splu(sparse_operator(side,0.5,edges).astype(complex)).solve
    # Warm up each path and test exactness.
    s1,s2=setup_green(),setup_lu()
    x,y=s1(b),s2(b)
    relative_error=float(np.linalg.norm(x-y)/np.linalg.norm(y))
    resid=float(np.linalg.norm(sparse_operator(side,0.5,edges)@x-b)/np.linalg.norm(b))
    assert relative_error<1e-10 and resid<1e-10,(side,k,seed,relative_error,resid)
    timings={}
    for label,setup in [('green',setup_green),('lu',setup_lu)]:
        total=[]; setup_times=[]; batch_times=[]
        for _ in range(repeats):
            t=time.perf_counter_ns();solver=setup(); t2=time.perf_counter_ns();solver(b);t3=time.perf_counter_ns()
            total.append((t3-t)/1e6);setup_times.append((t2-t)/1e6);batch_times.append((t3-t2)/1e6)
        timings[label]={'total_ms':median(total),'setup_ms':median(setup_times),'batch_ms':median(batch_times)}
    return dict(vertices=side*side,side=side,defects=k,seed=seed,rhs=rhs_count,
                relative_error=relative_error,residual=resid,**{label+'_ms':v['total_ms'] for label,v in timings.items()},
                green_setup_ms=timings['green']['setup_ms'],lu_setup_ms=timings['lu']['setup_ms'],
                green_batch_ms=timings['green']['batch_ms'],lu_batch_ms=timings['lu']['batch_ms'])

def evaluate(cal_seeds=(37,71),test_seeds=(113,177),repeats=3):
    sizes=[16,32]; ks=[0,4,16,64,128]
    allrows=[]
    for side in sizes:
        for k in ks:
            for seed in (*cal_seeds,*test_seeds):
                row=run_one(side,k,seed,repeats=repeats);row['split']='calibration' if seed in cal_seeds else 'heldout'
                allrows.append(row)
                print('n=%s k=%s seed=%s %s green=%.3f LU=%.3f'%(side*side,k,seed,row['split'],row['green_ms'],row['lu_ms']),flush=True)
    # Two choices are independently timed, but selection uses ONLY calibration seeds.
    routing={}
    for side in sizes:
        for k in ks:
            subset=[r for r in allrows if r['side']==side and r['defects']==k and r['split']=='calibration']
            g=median([r['green_ms'] for r in subset]);lu=median([r['lu_ms'] for r in subset])
            routing[f'{side*side}:{k}']='green' if g<=lu else 'lu'
    heldout=[]
    for r in allrows:
        if r['split']=='heldout':
            selected=routing[f"{r['vertices']}:{r['defects']}"]
            heldout.append({**r,'method':selected,'dispatched_ms':r[selected+'_ms'],
                            'oracle_ms':min(r['green_ms'],r['lu_ms']),
                            'dispatch_vs_lu':r['lu_ms']/r[selected+'_ms']})
    total_lu=sum(r['lu_ms'] for r in heldout);total_green=sum(r['green_ms'] for r in heldout)
    total_disp=sum(r['dispatched_ms'] for r in heldout);total_oracle=sum(r['oracle_ms'] for r in heldout)
    summary={'algorithm':'per-(N,k) median calibration, held-out seeded verification',
             'calibration_seeds':list(cal_seeds),'heldout_seeds':list(test_seeds),
             'repeats':repeats,'rhs':4,'shift':0.5,'thread_count':1,
             'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy_version,'processor':platform.processor()},
             'methods':routing,'heldout_cases':len(heldout),
             'heldout_total_ms':{'always_lu':total_lu,'always_green':total_green,'dispatched':total_disp,'oracle_lower_bound':total_oracle},
             'aggregate_speedup_vs_always_lu':total_lu/total_disp,
             'aggregate_speedup_vs_always_green':total_green/total_disp,
             'oracle_gap':total_disp/total_oracle,
             'heldout_wins_vs_lu':sum(x['dispatched_ms'] < x['lu_ms'] for x in heldout),
             'heldout_losses_vs_lu':sum(x['dispatched_ms'] > x['lu_ms'] for x in heldout),
             'max_rel_error':max(r['relative_error'] for r in allrows),
             'max_residual':max(r['residual'] for r in allrows),
             'limitations':['CPU-only; not GPU or CUDA','calibration cost not amortized here','fixed shift and RHS count',
                            'regular 2D torus with known coordinates','coarse grid of edit counts; no generalization guarantee']}
    here=Path(__file__).resolve().parent
    with (here/'all_cases.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
    with (here/'heldout.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(heldout[0]));w.writeheader();w.writerows(heldout)
    (here/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repeats',type=int,default=3); args=p.parse_args();evaluate(repeats=args.repeats)
