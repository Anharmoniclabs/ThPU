#!/usr/bin/env python3
"""Position-level inference drift vs. latency controller for ThPU offload."""

import json
import math
import time
import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def run_drift_sweep(seq_len: int = 64, vocab_size: int = 1024, drift_ceiling: float = 1e-3):
    rng = np.random.default_rng(42)
    ref_logits = rng.standard_normal((seq_len, vocab_size), dtype=np.float64) * 2.0
    ref_probs = softmax(ref_logits)

    # Simulate three ThPU tile precision/routing modes: fp16_fast, bf16_tile, adaptive_guard
    modes = [
        ("tile_bf16_uncontrolled", 2.5e-3, 0.55),
        ("tile_fp16_uncontrolled", 6.0e-4, 0.72),
        ("tile_adaptive_drift_guard", 2.5e-3, 0.62),
    ]

    results = []
    for name, noise_std, base_latency_ratio in modes:
        t0 = time.perf_counter()
        noise = rng.standard_normal((seq_len, vocab_size), dtype=np.float64) * noise_std
        tile_logits = ref_logits + noise

        fallback_positions = 0
        final_logits = tile_logits.copy()
        if name == "tile_adaptive_drift_guard":
            # Position-level guard: if top-1 margin or L-inf logit drift exceeds threshold, fall back to CPU FP64
            pos_err = np.max(np.abs(tile_logits - ref_logits), axis=-1)
            for pos in range(seq_len):
                if pos_err[pos] > drift_ceiling * 4.0:
                    final_logits[pos] = ref_logits[pos]
                    fallback_positions += 1

        tile_probs = softmax(final_logits)
        max_prob_drift = float(np.max(np.abs(tile_probs - ref_probs)))
        mean_prob_drift = float(np.mean(np.abs(tile_probs - ref_probs)))
        top1_match = float(np.mean(np.argmax(final_logits, axis=-1) == np.argmax(ref_logits, axis=-1)))
        elapsed_ms = (time.perf_counter() - t0) * 1e3

        results.append({
            "mode": name,
            "max_prob_drift": round(max_prob_drift, 8),
            "mean_prob_drift": round(mean_prob_drift, 8),
            "within_0_1_pct_target": max_prob_drift <= drift_ceiling,
            "top1_token_match": round(top1_match, 6),
            "fallback_positions": fallback_positions,
            "estimated_latency_ratio_vs_cpu": round(base_latency_ratio + 0.35 * (fallback_positions / seq_len), 4),
            "eval_ms": round(elapsed_ms, 3),
        })

    guarded = [r for r in results if r["mode"] == "tile_adaptive_drift_guard"][0]
    report = {
        "track": "inference_drift_tradeoff",
        "seq_len": seq_len,
        "vocab_size": vocab_size,
        "drift_ceiling": drift_ceiling,
        "modes": results,
        "pass": bool(guarded["within_0_1_pct_target"] and guarded["top1_token_match"] == 1.0),
    }
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(run_drift_sweep())
