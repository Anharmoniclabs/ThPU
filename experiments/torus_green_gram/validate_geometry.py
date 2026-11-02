#!/usr/bin/env python3
"""Test coordinate-map dependence of the implicit Green-Gram/Woodbury solver."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import splu
from warp_torus_defects import edits, sparse_operator
from warp_green_implicit import implicit_green_solver


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sides", type=int, nargs="+", default=[16, 32])
    p.add_argument("--seeds", type=int, nargs="+", default=[37, 71, 101])
    p.add_argument("--defects", type=int, default=64)
    p.add_argument("--shift", type=float, default=0.5)
    p.add_argument("--rhs", type=int, default=4)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    if any(s < 3 for s in args.sides) or args.defects < 1 or args.shift <= 0 or args.rhs < 1:
        p.error("Invalid test dimensions, defect count, shift, or RHS count")
    out = []
    for side in args.sides:
        n = side * side
        for seed in args.seeds:
            edit_rng, rhs_rng, perm_rng = map(
                np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
            changes = edits(side, args.defects, edit_rng)
            rhs = rhs_rng.normal(size=(n, args.rhs)) + 1j * rhs_rng.normal(size=(n, args.rhs))
            perm = perm_rng.permutation(n)
            inverse = np.argsort(perm)
            operator = sparse_operator(side, args.shift, changes)
            reference = splu(operator.astype(complex)).solve(rhs)
            solve = implicit_green_solver(side, args.shift, changes)
            normal = solve(rhs)
            rel = lambda x, y: float(np.linalg.norm(x - y) / np.linalg.norm(y))
            observed_rhs = rhs[perm]
            oracle = solve(observed_rhs[inverse])[perm]
            relabeled = changes.copy()
            relabeled[:, :2] = inverse[changes[:, :2]]
            wrong = implicit_green_solver(side, args.shift, relabeled)(observed_rhs)
            record = {
                "side": side, "vertices": n, "seed": seed, "defects": args.defects,
                "direct_error": rel(normal, reference),
                "known_map_error": rel(oracle, reference[perm]),
                "blind_map_error": rel(wrong, reference[perm]),
            }
            assert max(record["direct_error"], record["known_map_error"]) < 1e-10, record
            assert record["blind_map_error"] > 1e-3, record
            out.append(record)
    report = json.dumps(out, indent=2) + "\n"
    print(report, end="")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report)


if __name__ == "__main__":
    main()
