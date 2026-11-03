# WARP Toeplitz replication v1. Run as ONE cell in a fresh A100 Colab.
import os, sys, time, json, platform, hashlib, subprocess, shutil
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import scipy
from scipy.fft import rfft, irfft
from scipy.linalg import toeplitz, matmul_toeplitz
from threadpoolctl import threadpool_limits, threadpool_info
import torch
from IPython.display import display

def replicate():
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU Colab runtime for the device comparison.")
    N, L, workers = 4096, 8192, 6
    seeds, widths, reps, gate = (1701, 1702, 1703), (1, 512), 11, 1e-10
    order = np.random.default_rng(5309)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    directory = Path("/content") / f"warp_replication_{stamp}"
    directory.mkdir()
    raw, errors, setup, hashes = [], [], [], []
    sync = torch.cuda.synchronize

    def digest(a):
        return hashlib.sha256(a.tobytes(order="C")).hexdigest()

    def command(args):
        p = subprocess.run(args, capture_output=True, text=True)
        return p.stdout.strip() or p.stderr.strip()

    env = {
        "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "torch": str(torch.__version__), "cuda_build": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "cpu": command(["lscpu"]),
        "driver": command(["nvidia-smi", "--query-gpu=name,driver_version",
                           "--format=csv,noheader"]),
        "N": N, "L": L, "widths": widths, "seeds": seeds,
        "repetitions_per_input": reps, "workers": workers,
        "accuracy_gate": gate, "timing_order_seed": 5309,
        "timing": "Warm wall latency; GPU synchronized; fixed prepared operator.",
    }
    print(env["gpu"], "|", env["torch"], "|", env["driver"])

    def embedding(c, r):
        return np.concatenate((c, [0.0], r[:0:-1]))

    # Small audit: nonsymmetric coefficients, independently indexed reference.
    # Each basis vector recovers one whole column of the implied matrix.
    for n in (1, 3, 7, 16):
        c = np.arange(n, dtype=float) + 2
        r = -(np.arange(n, dtype=float) + 5)
        r[0] = c[0]
        exact = np.array([[c[i-j] if i >= j else r[j-i]
                           for j in range(n)] for i in range(n)])
        h = rfft(embedding(c, r))
        recovered = irfft(rfft(np.eye(n), n=2*n, axis=0) * h[:, None],
                          n=2*n, axis=0)[:n]
        np.testing.assert_allclose(recovered, exact, atol=1e-12, rtol=0)
    print("Basis-vector identity checks passed.")

    with threadpool_limits(limits=workers), \
         ThreadPoolExecutor(max_workers=workers) as pool, torch.inference_mode():
        env["native_libraries_under_limit"] = threadpool_info()

        for seed in seeds:
            rng = np.random.default_rng(seed)
            c, r = rng.standard_normal((2, N))
            r[0] = c[0]

            start = time.perf_counter()
            T = toeplitz(c, r)
            dense_setup = 1000 * (time.perf_counter() - start)
            start = time.perf_counter()
            H = rfft(embedding(c, r), workers=1)
            fft_setup = 1000 * (time.perf_counter() - start)
            Hgpu = torch.from_numpy(H.copy()).cuda()
            Tgpu = torch.from_numpy(T).cuda()
            sync()
            setup.append((seed, dense_setup, fft_setup, T.nbytes, H.nbytes))
            hashes.append((seed, "operator_c", digest(c)))
            hashes.append((seed, "operator_r", digest(r)))

            for B in widths:
                shape = (N, B)
                y = np.empty(shape)
                gx = torch.empty(shape, device="cuda", dtype=torch.float64)
                gy = torch.empty_like(gx)
                host_out = torch.empty(shape, dtype=torch.float64, pin_memory=True)
                pad = torch.zeros((B, L), device="cuda", dtype=torch.float64)
                freq = torch.empty((B, L//2+1), device="cuda",
                                   dtype=torch.complex128)
                spatial = torch.empty_like(pad)

                def cpu_block(x, first, last, inner):
                    slab = np.zeros((last-first, L))
                    slab[:, :N] = x[:, first:last].T
                    f = rfft(slab, axis=1, workers=inner)
                    f *= H
                    y[:, first:last] = irfft(f, n=L, axis=1,
                                               workers=inner)[:, :N].T

                def cpu_fft(x, outer):
                    if B == 1:
                        cpu_block(x, 0, 1, 1)
                    elif outer:
                        jobs = [pool.submit(cpu_block, x, j, min(j+16, B), 1)
                                for j in range(0, B, 16)]
                        for job in jobs:
                            job.result()
                    else:
                        for j in range(0, B, 128):
                            cpu_block(x, j, min(j+128, B), workers)
                    return y

                def gpu_fft():
                    pad[:, :N].copy_(gx.T)
                    torch.fft.rfft(pad, dim=1, out=freq)
                    freq.mul_(Hgpu)
                    torch.fft.irfft(freq, n=L, dim=1, out=spatial)
                    gy.copy_(spatial[:, :N].T)

                for input_id in range(2):
                    x = rng.standard_normal(shape)
                    ref = T @ x
                    host_x = torch.from_numpy(x).pin_memory()
                    gx.copy_(host_x)
                    sync()
                    hashes.append((seed, f"X_{B}_{input_id}", digest(x)))

                    def gpu_call(use_fft, transfer):
                        if transfer:
                            gx.copy_(host_x, non_blocking=True)
                        if use_fft:
                            gpu_fft()
                        else:
                            torch.mm(Tgpu, gx, out=gy)
                        if transfer:
                            host_out.copy_(gy, non_blocking=True)
                        sync()
                        return host_out if transfer else gy

                    methods = {
                        "CPU dense": lambda: np.matmul(T, x, out=y),
                        "CPU SciPy public": lambda: matmul_toeplitz(
                            (c, r), x, workers=workers, check_finite=False),
                        "CPU prepared FFT": lambda: cpu_fft(x, False),
                        "GPU dense resident": lambda: gpu_call(False, False),
                        "GPU FFT resident": lambda: gpu_call(True, False),
                        "GPU dense round trip": lambda: gpu_call(False, True),
                        "GPU FFT round trip": lambda: gpu_call(True, True),
                    }
                    if B > 1:
                        methods["CPU scheduled FFT"] = lambda: cpu_fft(x, True)

                    for name, fn in methods.items():
                        result = fn()
                        if isinstance(result, torch.Tensor):
                            result = result.cpu().numpy()
                        diff = np.asarray(result).reshape(shape) - ref
                        rel = float(np.linalg.norm(diff) / np.linalg.norm(ref))
                        errors.append((seed, B, input_id, name, rel,
                                       float(np.max(np.abs(diff))),
                                       bool(np.isfinite(rel) and rel <= gate)))
                        fn()  # Second warm-up.

                    for trial in range(reps):
                        for name in order.permutation(list(methods)):
                            start = time.perf_counter_ns()
                            methods[name]()
                            ms = (time.perf_counter_ns() - start) / 1e6
                            raw.append((seed, B, input_id, trial, name, ms))
                print(f"Completed operator {seed}, RHS={B}")

    t = pd.DataFrame(raw, columns=["seed","RHS","input","trial","method","ms"])
    e = pd.DataFrame(errors, columns=["seed","RHS","input","method",
                                      "relative_error","max_abs","pass"])
    units = t.groupby(["seed","RHS","input","method"]).ms.median().unstack()
    comparisons = []
    for (seed, B, i), u in units.iterrows():
        cpu = "CPU prepared FFT" if B == 1 else "CPU scheduled FFT"
        comparisons.append({
            "seed": seed, "RHS": B, "input": i,
            "CPU_dense_over_candidate": u["CPU dense"] / u[cpu],
            "SciPy_public_over_candidate": u["CPU SciPy public"] / u[cpu],
            "CPU_prepared_over_candidate": u["CPU prepared FFT"] / u[cpu],
            "GPU_dense_over_FFT_resident":
                u["GPU dense resident"] / u["GPU FFT resident"],
            "GPU_dense_over_FFT_round_trip":
                u["GPU dense round trip"] / u["GPU FFT round trip"],
            "CPU_candidate_ms": u[cpu],
            "GPU_FFT_resident_ms": u["GPU FFT resident"],
        })
    ratios = pd.DataFrame(comparisons)
    t.to_csv(directory/"raw_timings.csv", index=False)
    e.to_csv(directory/"accuracy.csv", index=False)
    ratios.to_csv(directory/"paired_results.csv", index=False)
    pd.DataFrame(setup, columns=["seed","CPU_dense_prepare_ms",
                 "CPU_FFT_prepare_ms","dense_bytes","spectrum_bytes"]
                 ).to_csv(directory/"setup_storage.csv", index=False)
    pd.DataFrame(hashes, columns=["seed","array","sha256"]
                 ).to_csv(directory/"data_hashes.csv", index=False)
    (directory/"environment.json").write_text(json.dumps(env, indent=2))
    source = get_ipython().history_manager.input_hist_raw[-1]
    (directory/"executed_cell.py").write_text(source)
    archive = shutil.make_archive(str(directory), "zip", directory)
    print("Accuracy failures:", int((~e["pass"]).sum()))
    print("Dense / prepared-spectrum bytes:", setup[0][-2] / setup[0][-1])
    display(ratios.round(3))
    print("Archive:", archive)
    assert e["pass"].all(), "Accuracy gate failed; inspect accuracy.csv."

replicate()