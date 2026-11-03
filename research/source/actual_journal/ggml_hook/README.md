# Fourth-arm CUDA RoPE substitution

This hook intercepts the ggml CUDA dispatch for an eligible forward RoPE node, copies the input and positions to the host, applies the split-half pair rotation in C++, and copies the output back into ggml's destination on its original CUDA stream. In the shipped Qwen2 model code these nodes rotate the query and key tensors in each attention layer. All other operations use the upstream implementation.

The supported case is F32 input/output, batched positions and heads in one sequence dimension, even full head width, plain NeoX pairing, and no fused KV-store or external frequency table. It handles positive frequency scaling and the native YaRN corrections. Unsupported layouts go through the native path. The GGUF, tokenizer, and weights are common to each arm.

## Build on a T4

From this package, in a Linux environment with the CUDA toolkit, C++ compiler, and Python 3.12+:

```sh
python ggml_hook/build_hook.py --work /content/thpu-hook-build
python -m pip install --force-reinstall --no-deps /content/thpu-hook-build/wheels/*.whl
```

The build uses the SHA-256-pinned PyPI 0.3.36 sdist, CUDA compute capability 7.5 and upstream CUDA graph support enabled. The work directory must be new. Add `--sdist /path/to/llama_cpp_python-0.3.36.tar.gz` to use an existing tarball. Use a fresh worker for every arm. The ordinary optimized native control leaves both `GGML_CUDA_DISABLE_GRAPHS` and `GGML_CUDA_DISABLE_FUSION` unset. The matched native control, validation, and timed substitution workers set both variables to `1` before llama.cpp initializes. Install the ordinary binding's runtime dependencies beforehand. The upstream wheel version is retained, so verify the actual library path plus a positive per-worker trace.

## Compare

For native controls use `THPU_HOOK_MODE=off`. For the fourth arm set `THPU_HOOK_MODE=on`, and give `THPU_HOOK_TRACE` a fresh absolute JSONL path in an existing directory. The active hook requires presence of the upstream graph-disable switch and verifies that its actual CUDA stream is outside capture before staging host transfers. The disabled hook returns immediately without imposing these restrictions. Every record includes the worker PID, tensor dimensions, number of plane rotations, and all transferred logical bytes. Each record is emitted after the final output copy has completed. If a graph takes no eligible route, the trace gate fails.

First run a separate validation arm with `THPU_HOOK_VALIDATE=1`. Every eligible operation evaluates both native CUDA RoPE and the host route on the same internal input. It rejects nonfinite output or relative L2 error above `5e-5`. Run the timed arm with validation unset, as verification adds a native operation and comparison transfer. In both cases trace I/O, synchronization and copies occur inside the measured workload.

```sh
python ggml_hook/check_trace.py /path/to/native_check.jsonl --pid WORKER_PID --verified
python ggml_hook/check_trace.py /path/to/timed_trace.jsonl --pid WORKER_PID
```

## Local numerical check

`python ggml_hook/test_host.py` compiles the same C++ rotation used in the plugin and compares it with explicit double-precision rotation matrices. `host_parity.json` records the eight executed cases. This kernel implements rotary positional encoding; it does not apply a Green–Gram solve. GPU-requested model buffers still reside where upstream llama.cpp places them. Measure whole-device and process memory to determine whether any residency changes in practice.
