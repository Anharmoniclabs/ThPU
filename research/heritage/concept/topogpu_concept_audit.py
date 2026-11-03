#!/usr/bin/env python3
"""QuantoniumOS Topological GPU: independent concept audit.

Scope: numerical braid algebra, RFT phase equivalence, simplified NoC routing.
Not a GPU implementation, quantum simulation speedup, or cycle-accurate simulator.
Dependencies: numpy (standard-library routing).
"""
from __future__ import annotations
import argparse
import collections
import json
import math
from pathlib import Path
import numpy as np


def braid_check():
    phi = (1 + math.sqrt(5)) / 2
    f = np.array([[1/phi, 1/math.sqrt(phi)], [1/math.sqrt(phi), -1/phi]], dtype=complex)
    r = np.diag(np.exp(1j * np.array([-4*math.pi/5, 3*math.pi/5])))
    a, b = r, f @ r @ f
    toy_q = np.exp(1j * math.pi / 5)
    toy = np.array([[0, toy_q], [1/toy_q, 0]], dtype=complex)
    def err(mat): return float(np.linalg.norm(mat))
    word = [(1, 1), (2, 1), (1, 1), (2, -1), (1, -1)]
    state = np.array([1.0 + 0j, 0j])
    for k, sign in word:
        op = a if k == 1 else b
        state = (op if sign == 1 else op.conj().T) @ state
    return {
        "toy_swap_squared_identity_error": err(toy @ toy - np.eye(2)),
        "route_dependent_two_vs_three_hops_state_error": err(toy @ toy @ np.array([1,0]) - toy @ toy @ toy @ np.array([1,0])),
        "toy_swap_unitary_error_for_unit_modulus_q": err(toy.conj().T @ toy - np.eye(2)),
        "toy_swap_nonunitary_error_for_q_2": err(np.array([[0,2],[0.5,0]],dtype=complex).T @ np.array([[0,2],[0.5,0]],dtype=complex)-np.eye(2)),
        "fibonacci_unitary_error_sigma1": err(a.conj().T @ a - np.eye(2)),
        "fibonacci_unitary_error_sigma2": err(b.conj().T @ b - np.eye(2)),
        "fibonacci_braid_relation_error": err(a @ b @ a - b @ a @ b),
        "fibonacci_sigma1_squared_identity_error": err(a @ a - np.eye(2)),
        "fibonacci_braid_word_final_norm": float(np.linalg.norm(state)),
        "braid_word": [[k,sgn] for k, sgn in word]
    }


def rft_check():
    rng = np.random.default_rng(20261102)
    n = 64
    x = rng.normal(size=n) + 1j * rng.normal(size=n)
    k = np.arange(n)
    phi = (1 + math.sqrt(5)) / 2
    beta, sigma = 0.6, 0.25
    frac = (k / phi) % 1
    phases = np.exp(2j*math.pi*beta*frac) * np.exp(1j*math.pi*sigma*k*k/n)
    dft = np.fft.fft(x, norm="ortho")
    fast_rft = phases * dft
    return {
        "n": n,
        "max_magnitude_difference_to_dft": float(np.max(np.abs(np.abs(fast_rft)-np.abs(dft)))),
        "max_unitarity_phase_error": float(np.max(np.abs(np.abs(phases)-1)))
    }


def graph(kind, side=8):
    n = side*side
    adjacency = {i:set() for i in range(n)}
    def connect(u,v):
        adjacency[u].add(v);adjacency[v].add(u)
    if kind in ("mesh","torus"):
        for r in range(side):
            for c in range(side):
                u = r*side+c
                if r+1 < side: connect(u, (r+1)*side+c)
                if c+1 < side: connect(u, r*side+c+1)
                if kind == "torus":
                    connect(u, ((r+1)%side)*side+c)
                    connect(u, r*side+((c+1)%side))
    elif kind == "hypercube":
        assert n & (n-1) == 0
        for u in range(n):
            for bit in range(int(math.log2(n))):
                connect(u, u ^ (1<<bit))
    else: raise ValueError(kind)
    return {i:tuple(sorted(neighbors)) for i,neighbors in adjacency.items()}


def paths_from_source(adj, src):
    paths = {src: (src,)}
    q=collections.deque([src])
    while q:
        u=q.popleft()
        for v in adj[u]:
            if v not in paths:
                paths[v] = paths[u]+(v,)
                q.append(v)
    return paths


def network_trial(kind, work, side=8):
    adj=graph(kind,side)
    cache={src: paths_from_source(adj,src) for src in adj}
    paths=[cache[src][dest] for src,dest in work]
    total_hops=sum(len(p)-1 for p in paths)
    curr=[0]*len(paths)
    live=set(range(len(paths)))
    tick=0
    blocked=0
    # Simplified synchronous store-and-forward: 1 departure per router/cycle,
    # arbitrarily deep queues, no return credits; NOT a hardware timing model.
    while live:
        tick+=1
        if tick>200000: raise RuntimeError('nonconvergent')
        selected=set()
        sending=set()
        for i in sorted(live, key=lambda i: ((i+tick)%len(paths),i)):
            u=paths[i][curr[i]]
            if len(paths[i])-1 == curr[i]:
                selected.add(i)
            elif u in sending:
                blocked+=1
            else:
                sending.add(u)
                selected.add(i)
        for i in selected:
            if curr[i] < len(paths[i])-1: curr[i]+=1
            else: live.remove(i)
    links=sum(len(v) for v in adj.values())//2
    return {
        'topology':kind, 'nodes':len(adj),'undirected_links':links,
        'max_degree':max(map(len,adj.values())),
        'packet_count':len(paths),
        'average_shortest_path_hops':float(total_hops/len(paths)),
        'total_packet_hops':total_hops,
        'toy_cycles_to_finish':tick,
        'toy_source_queue_stalls':blocked,
        'model':'unit-hop links; one output departure per node per cycle; unbounded queues; no credit/backpressure'
    }


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default=None)
    args=parser.parse_args()
    rng=np.random.default_rng(2401)
    n=64
    # Fixed source/destination pairs for all fabrics
    work=[(int(u),int(v)) for u,v in rng.integers(0,n,size=(512,2)) if u!=v]
    results={
        'braid_algebra':braid_check(),
        'fast_phi_rft':rft_check(),
        'routing_trials':[network_trial(kind,work) for kind in ('mesh','torus','hypercube')],
        'qualification':'Concept consistency only; toy NoC assumptions; not measured GPU speedup, silicon timing or quantum speedup.'
    }
    body=json.dumps(results, indent=2)
    print(body)
    if args.output:
        Path(args.output).write_text(body+'\n')
if __name__=='__main__':main()
