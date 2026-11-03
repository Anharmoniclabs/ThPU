#!/usr/bin/env python3
"""AnharmonicLabs WARP torus Green-function defect solver experiment.

Independent follow-on to warp_torus_defects.py (provided reference).  Compares
(1) explicit Green response Z via np.roll from the original script,
(2) implicit Green-gram Woodbury without storing Z, and
(3) SciPy sparse LU.

All solve shifted unit-weight torus Laplacian (L0+UCU.T+mu I)x=b and use
identical complex RHS and seeded alternating removed/added edges.

Timing: repeat medians of setup and 4-RHS batch, one thread.
Example: python warp_green_implicit.py --repeat 5 > green_results.csv
"""
import os
for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS',
                 'BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[variable]='1'
import csv
import argparse
import sys
import platform
from time import perf_counter
from statistics import median
import numpy as np
from scipy.linalg import lu_factor,lu_solve
from scipy.sparse.linalg import splu
from warp_torus_defects import torus_edges,edits,sparse_operator,fft_solver


def implicit_green_solver(side,shift,changes):
    """Build small Woodbury Gram directly with 4 Green lookups per edge pair.

    Uses x=R(b-U alpha) to avoid Nxk response matrix Z.  Requires two
    FFT-based R applications per solve after setup, not k precomputed rolls.
    """
    freq=4*np.sin(np.pi*np.arange(side)/side)**2
    symbol=shift+freq[:,None]+freq[None,:]
    def clean(rhs):
        grid=rhs.reshape(side,side,-1)
        coeff=np.fft.fft2(grid,axes=(0,1),norm='ortho')
        return np.fft.ifft2(coeff/symbol[:,:,None],axes=(0,1),norm='ortho').reshape(rhs.shape)
    if len(changes)==0:
        return clean
    a,b,delta=changes.T
    a=np.asarray(a,dtype=int);b=np.asarray(b,dtype=int)
    # Green: R_{u,v}=G((u-v) mod torus shape) for unit-weight periodic grid.
    green=np.fft.ifft2(1/symbol).real
    ar,ac=np.divmod(a,side);br,bc=np.divmod(b,side)
    def lookup(row1,col1,row2,col2):
        return green[(row1[:,None]-row2[None,:])%side,
                     (col1[:,None]-col2[None,:])%side]
    M=(lookup(ar,ac,ar,ac)-lookup(ar,ac,br,bc)
       -lookup(br,bc,ar,ac)+lookup(br,bc,br,bc))
    M[np.diag_indices_from(M)] += 1.0/delta
    factors=lu_factor(M.astype(complex))
    def solve(rhs):
        y=clean(rhs)
        alpha=lu_solve(factors,y[a]-y[b])
        corrected=rhs.copy()
        np.add.at(corrected,a,-alpha)
        np.add.at(corrected,b,alpha)
        return clean(corrected)
    return solve


def median_ms(function,repeat):
    times=[];value=None
    for _ in range(repeat):
        start=perf_counter();value=function();times.append((perf_counter()-start)*1000)
    return value,median(times)


def run(args):
    if args.shift<=0 or args.repeat<1 or args.rhs<1 or any(s<3 for s in args.sides):
        raise ValueError('shift, repeat, rhs must be positive and side >=3')
    writer=csv.writer(sys.stdout)
    writer.writerow(('side','vertices','defects','seed','rhs','shift',
                     'explicit_setup_ms','implicit_setup_ms','sparse_setup_ms',
                     'explicit_batch_ms','implicit_batch_ms','sparse_batch_ms',
                     'implicit_relative_error','implicit_relative_residual',
                     'explicit_relative_error','implicit_gram_max_delta'))
    rows=[]
    for side in args.sides:
        for seed in args.seeds:
            rand_edit,rand_rhs,_=map(np.random.default_rng,
                                    np.random.SeedSequence(seed).spawn(3))
            changes=edits(side,max(args.defects),rand_edit)
            n=side*side
            rhs=rand_rhs.normal(size=(n,args.rhs))+1j*rand_rhs.normal(size=(n,args.rhs))
            for k in args.defects:
                ch=changes[:k]
                factories=[lambda:fft_solver(side,args.shift,ch),
                           lambda:implicit_green_solver(side,args.shift,ch),
                           lambda:splu(sparse_operator(side,args.shift,ch).astype(complex)).solve]
                # Warm factor construction and batch solve then time each separately.
                for factory in factories:factory()(rhs)
                fitted=[];setups=[];applies=[];outs=[]
                for factory in factories:
                    sol,setup=median_ms(factory,args.repeat)
                    x,apply=median_ms(lambda:sol(rhs),args.repeat)
                    fitted.append(sol);setups.append(setup);applies.append(apply);outs.append(x)
                matrix=sparse_operator(side,args.shift,ch)
                def rel(actual,reference):
                    return float(np.linalg.norm(actual-reference)/np.linalg.norm(reference))
                e_imp=rel(outs[1],outs[2]); r_imp=rel(matrix@outs[1],rhs)
                e_exp=rel(outs[0],outs[2])
                if max(e_imp,r_imp,e_exp)>1e-10:
                    raise AssertionError(f'k={k},n={n}: error/residual {e_imp},{r_imp},{e_exp}')
                # An independent matrix check of the Green-gram; sample on small k.
                gram_delta=0.0
                if k>0:
                    ar,br,_=ch.T
                    u=np.zeros((n,k));u[ar,np.arange(k)]=1;u[br,np.arange(k)]-=1
                    symbol=args.shift+4*np.sin(np.pi*np.arange(side)/side)[:,None]**2+4*np.sin(np.pi*np.arange(side)/side)[None,:]**2
                    green=np.fft.ifft2(1/symbol).real
                    r0,c0=np.divmod(ar,side);r1,c1=np.divmod(br,side)
                    fast=(green[(r0[:,None]-r0[None,:])%side,(c0[:,None]-c0[None,:])%side]
                          -green[(r0[:,None]-r1[None,:])%side,(c0[:,None]-c1[None,:])%side]
                          -green[(r1[:,None]-r0[None,:])%side,(c1[:,None]-c0[None,:])%side]
                          +green[(r1[:,None]-r1[None,:])%side,(c1[:,None]-c1[None,:])%side])
                    # Compare gram vs explicit response implementation's Z. (No spare FFTs.)
                    Z=np.empty((n,k))
                    for j,(a,b) in enumerate(zip(ar,br)):
                        Z[:,j]=(np.roll(green,divmod(int(a),side),axis=(0,1))
                                -np.roll(green,divmod(int(b),side),axis=(0,1))).ravel()
                    gram_delta=float(np.max(abs(fast-(Z[ar]-Z[br]))))
                    if gram_delta>1e-10:raise AssertionError(f'Gram wrong {gram_delta}')
                row=[side,n,k,seed,args.rhs,args.shift,*setups,*applies,e_imp,r_imp,e_exp,gram_delta]
                writer.writerow(row);sys.stdout.flush();rows.append(row)
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--sides',nargs='+',type=int,default=[16,32])
    parser.add_argument('--defects',nargs='+',type=int,default=[0,1,4,16,64])
    parser.add_argument('--seeds',nargs='+',type=int,default=[37,71,101])
    parser.add_argument('--shift',type=float,default=0.5)
    parser.add_argument('--rhs',type=int,default=4)
    parser.add_argument('--repeat',type=int,default=5)
    args=parser.parse_args()
    run(args)
