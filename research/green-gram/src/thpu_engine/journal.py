"""Solver and benchmark definitions extracted from cell index 3 of the supplied journal.

Definitions below are byte-preserved from the cell. The CPU path has no PyTorch
dependency. Hardware-specific imports and single-thread settings are optional
here; use configure_journal_runtime() before reproducing the CUDA timing study.
"""
import csv
import json
import os
import platform
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.linalg import splu

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


def configure_journal_runtime():
    """Apply the original single-thread settings in a benchmark process."""
    if torch is None:
        raise RuntimeError("Install a CUDA-enabled PyTorch build to run the CUDA journal.")
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    torch.set_num_threads(1)
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False


@dataclass
class Config:
    sides: tuple = (16, 32)
    defects: tuple = (0, 1, 4, 16, 64)
    seeds: tuple = (37, 71, 101)
    rhs: int = 4
    shift: float = 0.5
    repeats: int = 5
    warmups: int = 2
    reuse_counts: tuple = (1, 16)
    out_dir: str = '/content/thpu_cuda_journal'
    enable_dense_cuda: bool = True

def torus_edges(side):
    indices = np.arange(side * side).reshape(side, side)
    u = np.repeat(indices.ravel(), 2)
    v = np.stack([np.roll(indices, -1, 1), np.roll(indices, -1, 0)], axis=-1).ravel()
    return u, v

def make_edits(side, count, rng):
    u, v = torus_edges(side)
    existing = {tuple(sorted(edge)) for edge in zip(u, v)}
    order = rng.permutation(len(u))
    additions = set()
    records = []
    for j in range(count):
        if j % 2 == 0:
            e = int(order[j // 2])
            records.append((int(u[e]), int(v[e]), -1))
        else:
            while True:
                a, b = sorted(map(int, rng.integers(side * side, size=2)))
                if a != b and (a, b) not in existing and (a, b) not in additions:
                    break
            additions.add((a, b))
            records.append((a, b, 1))
    return np.array(records, dtype=np.int64).reshape((-1, 3))

def make_problem(side, k, seed, rhs_count, shift):
    # Matches the seeded edit generation of warp_torus_defects.py.
    edits_rng, rhs_rng, _ = map(np.random.default_rng,
                               np.random.SeedSequence(int(seed)).spawn(3))
    changes = make_edits(side, k, edits_rng)
    rhs = rhs_rng.normal(size=(side * side, rhs_count)) + 1j * rhs_rng.normal(size=(side * side, rhs_count))
    return {'side': side, 'k': k, 'seed': seed, 'rhs': np.asarray(rhs, np.complex128),
            'changes': changes, 'shift': float(shift)}

def sparse_matrix(problem):
    side = problem['side']
    changes = problem['changes']
    u, v = torus_edges(side)
    a, b, delta = changes.T
    u, v = np.r_[u, a], np.r_[v, b]
    w = np.r_[np.ones(2 * side * side), delta.astype(np.float64)]
    rows = np.r_[u, v, u, v]
    cols = np.r_[u, v, v, u]
    data = np.r_[w, w, -w, -w]
    lap = sparse.coo_matrix((data, (rows, cols)), shape=(side * side, side * side)).tocsc()
    lap.eliminate_zeros()
    return lap.astype(np.complex128) + problem['shift'] * sparse.eye(side * side, format='csc', dtype=np.complex128)

def symbol_numpy(side, shift):
    freq = 4 * np.sin(np.pi * np.arange(side) / side)**2
    return shift + freq[:, None] + freq[None, :]

def cpu_green_factory(problem):
    side, changes = problem['side'], problem['changes']
    symbol = symbol_numpy(side, problem['shift'])
    def clean(rhs):
        grid = rhs.reshape((side, side, -1))
        return np.fft.ifft2(np.fft.fft2(grid, axes=(0,1), norm='ortho') /
                            symbol[..., None], axes=(0,1), norm='ortho').reshape(rhs.shape)
    if not len(changes):
        return clean
    a, b, delta = changes.T
    green = np.fft.ifft2(1.0 / symbol).real
    ar, ac = np.divmod(a, side)
    br, bc = np.divmod(b, side)
    def lookup(r1, c1, r2, c2):
        return green[(r1[:, None] - r2[None, :]) % side,
                     (c1[:, None] - c2[None, :]) % side]
    m = lookup(ar, ac, ar, ac) - lookup(ar, ac, br, bc) - lookup(br, bc, ar, ac) + lookup(br, bc, br, bc)
    m[np.diag_indices_from(m)] += 1.0 / delta
    from scipy.linalg import lu_factor, lu_solve
    factors = lu_factor(m.astype(np.complex128))
    def solve(rhs):
        y = clean(rhs)
        alpha = lu_solve(factors, y[a] - y[b])
        corrected = rhs.copy()
        np.add.at(corrected, a, -alpha)
        np.add.at(corrected, b, alpha)
        return clean(corrected)
    return solve

def torch_green_factory(problem, device, *, explicit=False):
    """Actual PyTorch FFT/LU kernels on the requested device (CUDA for main run)."""
    side, changes = problem['side'], problem['changes']
    dt = torch.float64
    # Transfer edge arrays as part of the timed GPU setup.
    a = torch.as_tensor(changes[:, 0].copy(), dtype=torch.long, device=device)
    b = torch.as_tensor(changes[:, 1].copy(), dtype=torch.long, device=device)
    delta = torch.as_tensor(changes[:, 2].copy(), dtype=dt, device=device)
    freq = 4 * torch.sin(torch.pi * torch.arange(side, dtype=dt, device=device) / side).square()
    symbol = problem['shift'] + freq[:, None] + freq[None, :]
    def clean(rhs):
        grid = rhs.reshape((side, side, -1))
        return torch.fft.ifft2(torch.fft.fft2(grid, dim=(0,1), norm='ortho') /
                               symbol[..., None], dim=(0,1), norm='ortho').reshape(rhs.shape)
    if not len(changes):
        return {'solve': clean, 'info': None}
    green = torch.fft.ifft2((1.0 / symbol).to(torch.complex128)).real
    ar, ac = torch.div(a, side, rounding_mode='floor'), a.remainder(side)
    br, bc = torch.div(b, side, rounding_mode='floor'), b.remainder(side)
    def lookup(r1, c1, r2, c2):
        return green[(r1[:, None] - r2[None, :]) % side,
                     (c1[:, None] - c2[None, :]) % side]
    if explicit:
        row = torch.arange(side * side, dtype=torch.long, device=device)
        rr, cc = torch.div(row, side, rounding_mode='floor'), row.remainder(side)
        z = lookup(rr, cc, ar, ac) - lookup(rr, cc, br, bc)
        gram = z.index_select(0, a) - z.index_select(0, b)
    else:
        z = None
        gram = lookup(ar, ac, ar, ac) - lookup(ar, ac, br, bc) - lookup(br, bc, ar, ac) + lookup(br, bc, br, bc)
    gram = gram + torch.diag(delta.reciprocal())
    lu, pivots, info = torch.linalg.lu_factor_ex(gram.to(torch.complex128), check_errors=False)
    def solve(rhs):
        y = clean(rhs)
        alpha = torch.linalg.lu_solve(lu, pivots, y.index_select(0, a) - y.index_select(0, b))
        if explicit:
            return y - z.to(torch.complex128) @ alpha
        corrected = rhs.clone()
        corrected.index_add_(0, a, -alpha)
        corrected.index_add_(0, b, alpha)
        return clean(corrected)
    return {'solve': solve, 'info': info}

def cuda_dense_factory(problem):
    # General-purpose dense CUDA reference; no claim it is the fastest CUDA solver.
    mat = sparse_matrix(problem).toarray()
    device_matrix = torch.as_tensor(mat, dtype=torch.complex128, device='cuda')
    lu, pivots, info = torch.linalg.lu_factor_ex(device_matrix, check_errors=False)
    return {'solve': lambda rhs: torch.linalg.lu_solve(lu, pivots, rhs), 'info': info}

def cpu_clock(fn, repeats, warmups):
    for _ in range(warmups):
        value = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        value = fn()
        times.append((time.perf_counter() - t0) * 1000)
    return value, statistics.median(times)

def cuda_clock(fn, repeats, warmups):
    """Both synchronized host elapsed time and stream CUDA-event elapsed time."""
    for _ in range(warmups):
        value = fn()
        torch.cuda.synchronize()
    host_ms, event_ms = [], []
    for _ in range(repeats):
        torch.cuda.synchronize()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        begin.record()
        value = fn()
        end.record()
        torch.cuda.synchronize()
        host_ms.append((time.perf_counter() - t0) * 1000)
        event_ms.append(begin.elapsed_time(end))
    return value, statistics.median(host_ms), statistics.median(event_ms)

def relative_error(x, y):
    return float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-300))

def make_row(problem, backend, *, setup_ms, batch_ms, error, residual,
             setup_gpu_ms=None, batch_gpu_ms=None, h2d_ms=0.0, d2h_ms=0.0,
             reuse_counts=(1,16)):
    row = {'vertices': problem['side'] ** 2, 'side': problem['side'],
           'defects': problem['k'], 'seed': problem['seed'],
           'rhs': problem['rhs'].shape[1], 'shift': problem['shift'],
           'backend': backend, 'dtype': 'complex128',
           'setup_wall_ms': setup_ms, 'batch_wall_ms': batch_ms,
           'setup_cuda_event_ms': setup_gpu_ms, 'batch_cuda_event_ms': batch_gpu_ms,
           'rhs_h2d_ms': h2d_ms, 'result_d2h_ms': d2h_ms,
           'relative_error': error, 'relative_residual': residual}
    for reuse in reuse_counts:
        row[f'total_{reuse}_batch_ms'] = setup_ms + h2d_ms + reuse * (batch_ms + d2h_ms)
    return row

def run_benchmark(config, *, require_cuda=True):
    """Full held-out CPU/CUDA comparison. Raises on missing CUDA (no silent fallback)."""
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU detected. In Colab choose Runtime > Change runtime type > GPU; do not treat CPU results as CUDA.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA benchmark requires an actual CUDA-enabled GPU.')
    output = Path(config.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0')
    environment = {
        'study': 'AnharmonicLabs ThPU GPU-vs-CPU controlled numerical solve',
        'platform': platform.platform(), 'python': sys.version,
        'numpy': np.__version__, 'scipy': scipy.__version__, 'torch': torch.__version__,
        'cuda_runtime': torch.version.cuda, 'cuda_device': torch.cuda.get_device_name(0),
        'cuda_capability': torch.cuda.get_device_capability(0),
        'torch_threads': torch.get_num_threads(),
        'config': asdict(config),
        'precision': 'complex128 both CPU and CUDA',
        'timing': 'median warmed repeat; CUDA walls synchronized; events show stream time',
        'limitation': 'GPU dense is not a tuned CUDA sparse solver; no CUDA sparse LU claim',
    }
    (output / 'environment.json').write_text(json.dumps(environment, indent=2, default=str) + '\n')
    print('CUDA:', environment['cuda_device'], '| PyTorch', torch.__version__, '| FP64 complex', flush=True)
    rows = []
    for side in config.sides:
        for seed in config.seeds:
            # Each k reuses the nested edit sequence by generating with same seed.
            for k in config.defects:
                p = make_problem(side, k, seed, config.rhs, config.shift)
                matrix = sparse_matrix(p)
                scipy_ref = splu(matrix).solve(p['rhs'])
                solvers = [
                    ('cpu_sparse_lu', lambda: splu(sparse_matrix(p)), lambda obj, rhs: obj.solve(rhs)),
                    ('cpu_green_gram', lambda: cpu_green_factory(p), lambda obj, rhs: obj(rhs)),
                ]
                for name, build, solve in solvers:
                    factor, setup_ms = cpu_clock(build, config.repeats, config.warmups)
                    x, batch_ms = cpu_clock(lambda: solve(factor, p['rhs']), config.repeats, config.warmups)
                    err = relative_error(x, scipy_ref)
                    residual = relative_error(matrix @ x, p['rhs'])
                    assert max(err, residual) < 1e-10, (name, side, k, seed, err, residual)
                    rows.append(make_row(p, name, setup_ms=setup_ms, batch_ms=batch_ms,
                                         error=err, residual=residual, reuse_counts=config.reuse_counts))
                b_cuda, h2d_ms, _ = cuda_clock(
                    lambda: torch.as_tensor(p['rhs'], dtype=torch.complex128, device=device),
                    config.repeats, config.warmups)
                gpu_factories = [
                    ('cuda_green_gram', lambda: torch_green_factory(p, device, explicit=False)),
                    ('cuda_explicit_woodbury', lambda: torch_green_factory(p, device, explicit=True)),
                ]
                if config.enable_dense_cuda:
                    gpu_factories.append(('cuda_dense_lu', lambda: cuda_dense_factory(p)))
                for name, build in gpu_factories:
                    core, setup_ms, setup_event = cuda_clock(build, config.repeats, config.warmups)
                    if core['info'] is not None:
                        assert int(core['info'].item()) == 0, (name, 'singular LU factorization')
                    x_cuda, batch_ms, batch_event = cuda_clock(
                        lambda: core['solve'](b_cuda), config.repeats, config.warmups)
                    x_numpy, d2h_ms, _ = cuda_clock(
                        lambda: x_cuda.detach().cpu().numpy(), config.repeats, config.warmups)
                    err = relative_error(x_numpy, scipy_ref)
                    residual = relative_error(matrix @ x_numpy, p['rhs'])
                    assert max(err, residual) < 1e-10, (name, side, k, seed, err, residual)
                    rows.append(make_row(p, name, setup_ms=setup_ms, batch_ms=batch_ms,
                                         setup_gpu_ms=setup_event, batch_gpu_ms=batch_event,
                                         h2d_ms=h2d_ms, d2h_ms=d2h_ms,
                                         error=err, residual=residual, reuse_counts=config.reuse_counts))
                    print(f'n={side*side:4d} k={k:3d} seed={seed:3d} {name:24} '
                          f'setup={setup_ms:8.3f}ms batch={batch_ms:8.3f}ms '
                          f'err={err:.2e}', flush=True)
                    del core, x_cuda
                del b_cuda
    if not rows:
        raise RuntimeError('No cases configured')
    path = output / 'results.csv'
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for side in config.sides:
        for k in config.defects:
            group = [r for r in rows if r['side']==side and r['defects']==k]
            cpu = statistics.median(r['total_1_batch_ms'] for r in group if r['backend']=='cpu_sparse_lu')
            for name in ('cpu_green_gram', 'cuda_green_gram', 'cuda_explicit_woodbury', 'cuda_dense_lu'):
                values = [r['total_1_batch_ms'] for r in group if r['backend']==name]
                if not values:
                    continue
                med = statistics.median(values)
                summary.append({'vertices':side*side, 'defects':k, 'backend':name,
                                'median_1batch_total_ms':med,
                                'speedup_vs_cpu_sparse_lu':cpu/med,
                                'count':len(values)})
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('Saved:', path, 'summary.json, environment.json', flush=True)
    print('Max relative numerical error:', max(r['relative_error'] for r in rows))
    return rows, summary

def cpu_smoke():
    """CPU-only mathematical check of torch kernel formulation. Not CUDA evidence."""
    max_error = 0.0
    for side, k in ((8, 0), (8, 4), (16, 16)):
        p = make_problem(side, k, 37, 4, 0.5)
        mat = sparse_matrix(p)
        truth = splu(mat).solve(p['rhs'])
        values = [cpu_green_factory(p)(p['rhs'])]
        b = torch.tensor(p['rhs'], dtype=torch.complex128)
        for explicit in (False, True):
            core = torch_green_factory(p, torch.device('cpu'), explicit=explicit)
            if core['info'] is not None:
                assert int(core['info'].item()) == 0
            values.append(core['solve'](b).detach().numpy())
        for value in values:
            error = relative_error(value, truth)
            residual = relative_error(mat @ value, p['rhs'])
            max_error = max(max_error, error, residual)
            assert max(error, residual) < 1e-10, (side, k, error, residual)
    print(f'PASS CPU-only torch formulation smoke: 3 cases, max error/residual {max_error:.3e}; not a GPU benchmark')
