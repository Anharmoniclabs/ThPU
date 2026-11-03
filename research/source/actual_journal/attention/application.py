"""CPU/CUDA memory-cap experiment with a stock PyTorch TransformerEncoderLayer."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np


MIB = 1024**2
DIM, HEADS, FFN, SEED = 64, 8, 128, 6377
SHORT = 64
RTOL, ATOL = 3e-4, 3e-5


def digest(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def vm_size():
    fields = Path("/proc/self/status").read_text().splitlines()
    return int(next(line for line in fields if line.startswith("VmSize:")).split()[1]) * 1024


def layer(torch):
    return torch.nn.TransformerEncoderLayer(
        d_model=DIM, nhead=HEADS, dim_feedforward=FFN, dropout=0.0,
        batch_first=True, norm_first=True,
    ).eval()


def prepare(args):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    model = layer(torch)
    x = torch.randn(1, args.tokens, DIM)
    torch.save({"state": model.state_dict(), "x": x}, args.fixture)


def manual_oracle(torch, model, x):
    """Short FP64 causal reference. No F.scaled_dot_product_attention call."""
    import torch.nn.functional as f
    x = x.double()
    model.double()
    h = model.norm1(x)
    projections = f.linear(h, model.self_attn.in_proj_weight, model.self_attn.in_proj_bias)
    q, k, v = [
        part.reshape(1, x.shape[1], HEADS, DIM // HEADS).transpose(1, 2)
        for part in projections.chunk(3, dim=-1)
    ]
    scores = (q @ k.transpose(-2, -1)) / (DIM // HEADS)**0.5
    mask = torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device).triu_(1)
    scores.masked_fill_(mask, float("-inf"))
    context = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape_as(x)
    x = x + model.self_attn.out_proj(context)
    return x + model.linear2(model.activation(model.linear1(model.norm2(x))))


def capacity(torch, args):
    cap = args.cap_mib * MIB
    if args.device == "cpu":
        base = vm_size()
        prior_soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        limits = [base + cap]
        limits += [x for x in (prior_soft, hard) if x != resource.RLIM_INFINITY]
        limit = min(limits)
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
        return {"scope": "Linux RLIMIT_AS for this CPU process", "baseline_bytes": base,
                "requested_headroom_bytes": cap, "limit_bytes": limit,
                "effective_headroom_bytes": limit - base}
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device unavailable")
    device = torch.cuda.current_device()
    total = torch.cuda.get_device_properties(device).total_memory
    if cap > total:
        raise ValueError(f"Requested CUDA cap exceeds device memory ({total} bytes)")
    torch.cuda.set_per_process_memory_fraction(cap / total, device)
    torch.cuda.reset_peak_memory_stats(device)
    return {"scope": "PyTorch CUDA caching allocator only", "limit_bytes": cap,
            "total_device_bytes": total, "name": torch.cuda.get_device_name(device)}


def worker(args):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Keep the stock layer on its public SDPA path for all four arms.
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    trace = None
    context = nullcontext()
    if args.arm == "math":
        context = sdpa_kernel(SDPBackend.MATH)
    if args.arm == "fused":
        fused = SDPBackend.FLASH_ATTENTION if args.device == "cpu" else SDPBackend.EFFICIENT_ATTENTION
        context = sdpa_kernel(fused)

    record = {"arm": args.arm, "device": args.device, "tokens": args.tokens, "cap_mib": args.cap_mib,
              "torch": str(torch.__version__), "fixture_sha256": digest(args.fixture),
              "dtype": "float64" if args.arm == "oracle" else "float32",
              "native_mha_fastpath": False, "threads": torch.get_num_threads()}
    started = time.monotonic()
    stage = "capacity"
    try:
        record["cap"] = capacity(torch, args)
        if args.arm == "thpu":
            stage = "load_candidate_runtime"
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from attention.runtime import AttentionRuntime
            trace = AttentionRuntime("tiled", q_tile=32, k_tile=128)
            context = trace
        stage = "load_model_and_input"
        data = torch.load(args.fixture, map_location="cpu", weights_only=True)
        model = layer(torch)
        model.load_state_dict(data["state"])
        x = data["x"][:, :args.tokens].to(args.device)
        model.to(args.device)
        del data
        with torch.inference_mode():
            if args.arm == "oracle":
                stage = "independent_oracle"
                result = manual_oracle(torch, model, x)
            else:
                stage = "mask"
                # Stock MHA requires a real mask to accept the is_causal hint.
                mask = torch.ones(args.tokens, args.tokens, dtype=torch.bool, device=args.device).triu_(1)
                stage = "encoder_forward"
                if args.device == "cuda":
                    torch.cuda.synchronize()
                forward_start = time.monotonic()
                with context:
                    result = model(x, src_mask=mask, is_causal=True)
                if args.device == "cuda":
                    torch.cuda.synchronize()
                record["forward_seconds"] = time.monotonic() - forward_start
        if trace is not None:
            record["interception"] = trace.summary()
            trace.require_calls()
            if trace.calls != 1:
                raise RuntimeError(f"Expected one intercepted SDPA call; saw {trace.calls}")
            call = trace.trace[0]
            if not call["is_causal"] or call["q"] != [1, HEADS, args.tokens, DIM // HEADS]:
                raise RuntimeError("Intercepted SDPA did not receive the expected causal head layout")
        stage = "validate_and_export"
        if tuple(result.shape) != (1, args.tokens, DIM) or not torch.isfinite(result).all():
            raise ValueError("Non-finite output or shape mismatch")
        np.save(args.array, result.detach().cpu().numpy(), allow_pickle=False)
        record["status"] = "completed"
    except Exception as exc:
        message = str(exc)
        low = message.lower()
        if isinstance(exc, MemoryError) or any(term in low for term in (
                "out of memory", "cannot allocate memory", "can't allocate memory", "failed to allocate",
                "defaultcpuallocator: not enough memory")):
            status = "out_of_memory"
        elif "cuda device unavailable" in low:
            status = "cuda_unavailable"
        elif args.arm == "fused" and ("no available kernel" in low or "no viable backend" in low):
            status = "unsupported_fused_backend"
        else:
            status = "error"
        record.update(status=status, error_type=type(exc).__name__, error=message, stage=stage)
        if trace is not None:
            record["interception"] = trace.summary()
    record["elapsed_seconds"] = time.monotonic() - started
    record["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if args.device == "cuda" and "cap" in record:
        record["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        record["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    args.record.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def compare(path, reference):
    x = np.load(path).astype(np.float64)
    y = np.load(reference).astype(np.float64)
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        return {"pass": False, "reason": "shape or finite mismatch"}
    delta = x - y
    return {"pass": bool(np.allclose(x, y, atol=ATOL, rtol=RTOL)),
            "max_abs": float(np.abs(delta).max()),
            "relative_l2": float(np.linalg.norm(delta.ravel()) / np.linalg.norm(y.ravel()))}


def experiment(args):
    if args.tokens < SHORT or not (0 < args.cap_mib < args.roomy_mib):
        raise ValueError("Require tokens >= 64 and 0 < cap-mib < roomy-mib")
    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out / f"stock_encoder_{args.device}.json"
    script = str(Path(__file__).resolve())
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MALLOC_ARENA_MAX="1")
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        probe = subprocess.run(
            [sys.executable, "-c", "import json, torch; available = torch.cuda.is_available(); "
             "print(json.dumps({'available': available, 'torch': str(torch.__version__), "
             "'name': torch.cuda.get_device_name(0) if available else None}))"],
            env=env, check=True, capture_output=True, text=True)
        info = json.loads(probe.stdout)
        if not info["available"]:
            record = {"status": "cuda_unavailable", "device": "cuda", "environment": info,
                      "rows": [], "capacity_against_math": None,
                      "capacity_against_native_auto": None}
            report_path.write_text(json.dumps(record, indent=2) + "\n")
            print(f"CUDA unavailable; GPU experiment skipped: {report_path}")
            return
    with tempfile.TemporaryDirectory(prefix="thpu-stock-encoder-") as tmp:
        tmp = Path(tmp)
        fixture = tmp / "fixture.pt"
        prefix = [sys.executable, script]
        subprocess.run(prefix + ["--mode", "prepare", "--tokens", str(args.tokens),
                                 "--fixture", str(fixture)], check=True, env=env)
        report = {"fixture_sha256": digest(fixture), "seed": SEED,
                  "stock_module": "torch.nn.TransformerEncoderLayer", "batch": 1,
                  "heads": HEADS, "hidden_dim": DIM, "feedforward_dim": FFN, "layers": 1,
                  "tokens": args.tokens, "dtype": "float32", "dropout": 0.0,
                  "short_oracle": "Independent explicit FP64 attention and encoder equations on CPU",
                  "tolerances": {"rtol": RTOL, "atol": ATOL}, "rows": []}
        arms = ("math", "auto", "fused", "thpu")
        jobs = [("short_oracle", "oracle", SHORT, args.roomy_mib, "cpu")]
        jobs += [("short", arm, SHORT, args.cap_mib, args.device) for arm in arms]
        jobs += [("roomy", "math", args.tokens, args.roomy_mib, args.device)]
        jobs += [("capped", arm, args.tokens, args.cap_mib, args.device) for arm in arms]
        for phase, arm, tokens, cap, device in jobs:
            name = f"{phase}_{arm}"
            out = tmp / f"{name}.json"
            arr = tmp / f"{name}.npy"
            cmd = prefix + ["--mode", "worker", "--device", device, "--arm", arm,
                            "--cap-mib", str(cap), "--tokens", str(tokens),
                            "--fixture", str(fixture), "--record", str(out), "--array", str(arr)]
            try:
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=args.timeout)
                if proc.returncode != 0 or not out.exists():
                    row = {"status": "worker_failed", "returncode": proc.returncode,
                           "stderr_tail": proc.stderr[-2000:]}
                else:
                    row = json.loads(out.read_text())
                    if row["fixture_sha256"] != report["fixture_sha256"]:
                        raise RuntimeError("Sealed fixture mismatch")
            except subprocess.TimeoutExpired:
                row = {"status": "timeout"}
            row.update(phase=phase, arm=arm, tokens=tokens, cap_mib=cap, device=device)
            if row["status"] == "completed" and phase in ("short", "capped"):
                refname = "short_oracle_oracle" if phase == "short" else "roomy_math"
                ref = tmp / f"{refname}.npy"
                row["parity"] = compare(arr, ref) if ref.exists() else {"pass": False, "reason": "missing reference"}
            report["rows"].append(row)
            print(f"{device} {phase} {arm}: {row['status']} {row.get('parity', '')}", flush=True)
            report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        def get(phase, arm):
            return next(r for r in report["rows"] if r["phase"] == phase and r["arm"] == arm)

        def passed(phase, arm):
            a = get(phase, arm)
            return a["status"] == "completed" and a.get("parity", {}).get("pass") is True

        reference_ok = passed("short", "math") and get("roomy", "math")["status"] == "completed"
        verified = reference_ok and passed("short", "thpu") and passed("capped", "thpu")
        report["capacity_against_math"] = bool(
            verified and get("capped", "math")["status"] == "out_of_memory")
        report["capacity_against_native_auto"] = bool(
            verified and passed("short", "auto") and get("capped", "auto")["status"] == "out_of_memory")
        report["native_auto_matches_roomy_reference"] = passed("capped", "auto")
        report["native_fused_matches_roomy_reference"] = passed("capped", "fused")
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Report {report_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--cap-mib", type=int, default=384)
    p.add_argument("--roomy-mib", type=int, default=3072)
    p.add_argument("--timeout", type=int, default=300, help="seconds per subprocess")
    p.add_argument("--mode", choices=("experiment", "prepare", "worker"), default="experiment",
                   help=argparse.SUPPRESS)
    p.add_argument("--fixture", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--array", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--record", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--arm", choices=("math", "auto", "fused", "thpu", "oracle"),
                   help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.mode == "prepare":
        prepare(args)
    elif args.mode == "worker":
        worker(args)
    else:
        experiment(args)


if __name__ == "__main__":
    main()
