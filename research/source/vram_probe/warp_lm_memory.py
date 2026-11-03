"""Compare two implementations of the archived WARP-003 LM using fixed weights."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from types import MethodType

import numpy as np


ASSETS = Path(__file__).resolve().parent / "assets"
EXPECTED_HASH = "00d5383d48af8886372cd239af3dcdaacdeee7d4a7ce324fd78a2b598a4d01f2"
EXPECTED_SOURCE = "82525102ad8188d15d06917f5dcbbaeb91cd526da77c64206771c8bfd8144dfe"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def edge_forward(self, x):
    """Evaluate B diag(w) B.T by weighted nearest-neighbor differences."""
    import torch
    from torch.nn import functional as F

    b, t, d = x.shape
    z = x.reshape(b, t, self.groups, self.n)
    side = math.isqrt(self.n)
    grid = z.reshape(b, t, self.groups, side, side)
    weights = F.softplus(self.edge_weights).reshape(self.groups, side, side, 2)
    horizontal = (grid.roll(-1, -1) - grid) * weights[..., 0]
    vertical = (grid.roll(-1, -2) - grid) * weights[..., 1]
    graph = (horizontal.roll(1, -1) - horizontal + vertical.roll(1, -2) - vertical).reshape_as(z)

    ft = torch.fft.rfft(z, dim=-1)
    phases = self.phase.clone()
    phases = torch.cat((torch.zeros_like(phases[:, :1]), phases[:, 1:-1],
                        torch.zeros_like(phases[:, -1:])), dim=-1)
    rotated = torch.fft.irfft(ft * torch.exp(1j * phases)[None, None, :, :], n=self.n, dim=-1)
    mixed = (rotated - z) - 0.1 * graph + self.vertex_potential[None, None, :, :] * z
    return self.proj(mixed.reshape(b, t, d)) * torch.sigmoid(self.gate)


def worker(args):
    import torch

    sys.path.insert(0, str(ASSETS))
    import warp_topological_lm as original

    gpu = args.device == "cuda"
    if gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but PyTorch reports no CUDA device")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    if gpu:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()

    checkpoint = torch.load(ASSETS / "warp.pt", map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    context = cfg["context"] if args.context is None else args.context
    if not 1 <= context <= cfg["context"]:
        raise ValueError(f"context must lie in [1, {cfg['context']}]")
    model = original.LM(len(checkpoint["chars"]), cfg["context"], cfg["width"], cfg["heads"],
                        cfg["layers"], cfg["side"], checkpoint["variant"])
    model.load_state_dict(checkpoint["model"], strict=True)
    if args.worker == "edge":
        for block in model.blocks:
            mixer = block.mixer
            if not torch.equal(mixer.B, original.incidence(cfg["side"], "cpu")):
                raise ValueError("checkpoint incidence differs from the regular torus assumption")
            del mixer.B  # The edge implementation needs only the periodic coordinates.
            mixer.forward = MethodType(edge_forward, mixer)
    del checkpoint
    model.eval().to(args.device)
    if gpu:
        torch.cuda.synchronize()
    weights_loaded = torch.cuda.memory_allocated() if gpu else None
    inputs = np.load(Path(args.workdir) / "ids.npy")
    if context != inputs.shape[-1]:
        raise ValueError("input token count differs from requested context")
    outputs, times = [], []
    with torch.inference_mode():
        for i in range(args.warmups + len(inputs)):
            tokens = torch.as_tensor(inputs[max(0, i - args.warmups)], device=args.device)
            if gpu:
                torch.cuda.synchronize()
            start = time.perf_counter()
            logits, _ = model(tokens)
            if gpu:
                torch.cuda.synchronize()
            duration_ms = (time.perf_counter() - start) * 1000
            if i >= args.warmups:
                times.append(duration_ms)
                outputs.append(logits.to("cpu").numpy().copy())
            del tokens, logits

    metrics = {
        "variant": args.worker,
        "device": torch.cuda.get_device_name(0) if gpu else "cpu",
        "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
        "parameters": sum(p.numel() for p in model.parameters()),
        "dtype": str(next(model.parameters()).dtype),
        "live_after_model_load_bytes": weights_loaded,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if gpu else None,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if gpu else None,
        "median_forward_wall_ms_excluding_transfers": statistics.median(times),
    }
    np.save(Path(args.workdir) / f"{args.worker}.npy", np.stack(outputs))
    (Path(args.workdir) / f"{args.worker}.json").write_text(json.dumps(metrics))


def compare(args):
    if min(args.batch_size, args.batches) < 1 or args.warmups < 0 or args.seed < 0:
        raise ValueError("batch size and measured batch count must be positive; seed and warmups nonnegative")
    context = args.context if args.context is not None else 48
    if not 1 <= context <= 48:
        raise ValueError("the archived checkpoint supports context lengths 1 through 48")
    if sha256(ASSETS / "warp.pt") != EXPECTED_HASH:
        raise ValueError("checkpoint does not match the archived SHA-256")
    if sha256(ASSETS / "warp_topological_lm.py") != EXPECTED_SOURCE:
        raise ValueError("reference model source does not match the archived SHA-256")
    ids = np.random.default_rng(args.seed).integers(0, 30, size=(args.batches, args.batch_size, context),
                                                    dtype=np.int64)
    report = {
        "model": "WARP-003 char LM", "checkpoint_sha256": EXPECTED_HASH,
        "source_sha256": sha256(ASSETS / "warp_topological_lm.py"),
        "requested_device": args.device, "input_source": "uniform random token IDs in [0, 30)",
        "seed": args.seed, "context": context, "batches": args.batches, "batch_size": args.batch_size,
        "warmup_batches": args.warmups, "token_ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
        "variants": [], "metric_scope": "CUDA memory is the PyTorch allocator high-water mark from model placement through all forwards, including warmups. Process/driver memory is not sampled here.",
    }
    with tempfile.TemporaryDirectory() as directory:
        data = Path(directory)
        np.save(data / "ids.npy", ids)
        for variant in ("dense", "edge"):
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", variant,
                       "--workdir", directory, "--device", args.device, "--seed", str(args.seed),
                       "--context", str(context), "--warmups", str(args.warmups)]
            env = os.environ.copy()
            if args.device == "cpu":
                env["CUDA_VISIBLE_DEVICES"] = ""
            proc = subprocess.run(command, env=env, capture_output=True, text=True)
            if proc.returncode:
                report.update(status="unavailable_or_failed", failed_variant=variant,
                              error=proc.stderr.strip()[-1200:])
                return report
            report["variants"].append(json.loads((data / f"{variant}.json").read_text()))
        baseline, candidate = (np.load(data / f"{v}.npy") for v in ("dense", "edge"))
    delta = candidate.astype(np.float64) - baseline
    rel = np.linalg.norm(delta, axis=-1) / np.maximum(np.linalg.norm(baseline.astype(np.float64), axis=-1), 1e-30)
    finite = bool(np.isfinite(rel).all())
    abs_max = float(np.abs(delta).max()) if finite else None
    rel_max = float(rel.max()) if finite else None
    matches = int(np.sum(candidate.argmax(axis=-1) == baseline.argmax(axis=-1)))
    report.update(max_abs_logit_error=abs_max, worst_position_relative_logit_l2=rel_max,
                  top1_matches=matches, positions=ids.size, parity_tolerances={
                      "max_abs_logit_error": 1e-4, "worst_position_relative_logit_l2": 1e-5,
                      "top1_matches": "all"})
    parity = finite and abs_max <= 1e-4 and rel_max <= 1e-5 and matches == ids.size
    report["status"] = "parity_pass" if parity else "parity_fail"
    if args.device == "cuda":
        dense, edge = report["variants"]
        report["allocated_bytes_saved_dense_minus_edge"] = dense["peak_cuda_allocated_bytes"] - edge["peak_cuda_allocated_bytes"]
        report["reserved_bytes_saved_dense_minus_edge"] = dense["peak_cuda_reserved_bytes"] - edge["peak_cuda_reserved_bytes"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--context", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--report", type=Path, default=Path("warp003_probe.json"))
    parser.add_argument("--worker", choices=("dense", "edge"), help=argparse.SUPPRESS)
    parser.add_argument("--workdir", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return 0
    report = compare(args)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))
    return int(report["status"] != "parity_pass")


if __name__ == "__main__":
    raise SystemExit(main())
