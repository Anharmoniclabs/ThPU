# Original WARP entry point

The two solver files in this folder are byte-identical copies from the AnharmonicLabs release `AnharmonicLabs_WARP_GreenGram_Experiment.zip`. Both came from its `AnharmonicLabs_WARP_GreenGram/` directory. The archive SHA-256 is `ff818ccb4fc3c654feee90f05e3dbc54db66ad6384d6156f6b5acebe76808f58`.

| File | SHA-256 |
| --- | --- |
| `warp_green_implicit.py` | `d81dc2323ffaf4a460d9ff16bf906d714b012330ff6cfac804b220644ba11303` |
| `warp_torus_defects.py` | `83b0e0f4f8296fcbdb6e2328e7bb0ce2362f0201241755755d7d592abe27c53d` |

From the ThPU folder, run the archived entry point with its original explicit Green, implicit Green-Gram and SciPy sparse LU comparisons.

```bash
python legacy/check_legacy.py --seed-count 2048 --report legacy/original_seed_gate.json
python -m pytest tests/test_legacy.py
```

The wrapper passes a configuration to `warp_green_implicit.run(args)` and reads the CSV it emits. It verifies every seed, side and defect combination appears once, checks the RHS and shift in each row, and enforces a strict finite threshold on forward error, residual, explicit-solver error and maximum absolute Gram-entry discrepancy. The historical driver warms each backend and uses one timing repeat in this accuracy check. Timing is outside its acceptance criteria.

The bundled results use seeds 0–2047 independently to generate complex RHS and edge edits for a 4×4 periodic graph with 0 or 4 defects, shift 0.5 and 2 RHS. Use `--sides`, `--defects`, `--rhs`, `--shift`, `--seed-start` and `--seed-count` to change this profile. Even at zero defects the right-hand sides vary by seed.

The original driver explicitly constructs an N×k response array in its reference method and its Gram-check diagnostics. Measure the isolated implicit factory when profiling the claimed storage savings.
