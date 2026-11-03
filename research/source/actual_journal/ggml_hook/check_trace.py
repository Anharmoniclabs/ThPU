"""Validate a unique worker's JSONL after a completed fourth-arm GGUF inference."""
import argparse
import json
import math
from pathlib import Path


def summarize(path, pid, verified):
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    if not rows:
        raise ValueError("No actual routed operations")
    for row in rows:
        if (row["pid"] != pid or row["op"] != "rope_neox" or row["backend"] != "cpu"
                or row["requested_backend"] != "cuda" or row["finite"] is not True
                or row["native_checked"] is not verified):
            raise ValueError(f"Wrong worker, dispatch, finite or validation status: {row}")
        h, n, d = [row[k] for k in ("heads", "positions", "head_dim")]
        if min(h, n, d) <= 0 or d % 2:
            raise ValueError("Invalid rotation shape")
        payload = 4 * h * n * d
        expected = {"rotation_pairs": h*n*d//2, "input_bytes": payload, "output_bytes": payload,
                    "position_bytes": 4*n, "transfer_d2h_bytes": payload*(1+verified)+4*n,
                    "transfer_h2d_bytes": payload}
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError("Inconsistent shape or transfer counts")
        if verified and not (math.isfinite(row["relative_l2"]) and 0 <= row["relative_l2"] <= 5e-5):
            raise ValueError("Native reference accuracy failed")
    return {"pid": pid, "calls": len(rows), "native_checked": verified,
            **{k: sum(r[k] for r in rows) for k in ("rotation_pairs", "transfer_d2h_bytes", "transfer_h2d_bytes")},
            "max_relative_l2_vs_native": max(r["relative_l2"] for r in rows) if verified else None}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("--pid", type=int, required=True)
    p.add_argument("--verified", action="store_true")
    a = p.parse_args()
    print(json.dumps(summarize(a.trace, a.pid, a.verified), indent=2))
