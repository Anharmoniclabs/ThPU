# WARP-003 checkpoint and source

The November 2, 2026 archive supplied the two original files below. The harness loads the original model definition unchanged for the dense reference. It loads the same state dictionary for the alternative and changes only the application of the periodic weighted graph Laplacian. The input corpus for the probe is seeded synthetic token IDs. The test addresses numerical parity on this checkpoint.

| Original file | SHA-256 |
|---|---|
| warp.pt | 00d5383d48af8886372cd239af3dcdaacdeee7d4a7ce324fd78a2b598a4d01f2 |
| warp_topological_lm.py | 82525102ad8188d15d06917f5dcbbaeb91cd526da77c64206771c8bfd8144dfe |

The WARP-003 checkpoint contains 115,786 learned parameters, a character vocabulary of 30, context length 48, two blocks, four heads and hidden width 64. For each hidden group the reference graph operation forms a dense Laplacian from the (4\times4) torus incidence. The edge variant evaluates the same operation with nearest-neighbor differences. Both retain the learned attention, FFT, and feed-forward computations. This mixer does not call the ThPU Green-Gram solver.

Run `python warp_lm_memory.py --device cuda --report warp003_cuda.json` from the probe directory on a CUDA host with NumPy and PyTorch. Use `--device cpu` for a PyTorch CPU reference. Each arm runs in its own fresh process. A positive value in `allocated_bytes_saved_dense_minus_edge` indicates a smaller peak allocated byte count for the edge variant on that hardware and input shape. Reserved bytes include PyTorch allocator caching. The harness reports median forward latency excluding transfers. Device-wide and process-level driver VRAM need separate instrumentation. The launcher keeps CUDA failures explicit.

`check_mixer.py` and `mixer_parity.json` document the NumPy CPU transcription run with the archived weights on 40 random sequences. Reproduce it with `OPENBLAS_NUM_THREADS=1 python assets/check_mixer.py` from the probe directory. It compares two NumPy paths using random token inputs. The PyTorch dense-versus-edge memory probe requires a separate run. No dedicated GPU memory reading was available on the host that produced the NumPy result.
