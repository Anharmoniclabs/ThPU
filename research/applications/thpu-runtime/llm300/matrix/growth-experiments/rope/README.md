# Four versus eight logical ThPU addresses for Grok rotary attention

The test uses the Grok operator fixture from commit `b05af7414d4c50a5cb6c8a38ddcd3a4b1212ab85`. It builds two versions of that fixture and compares every returned FP32 value with the pinned GGML CPU operator on the same inputs. Both versions execute the distributed ThPU limb arithmetic and functional QMUL instruction implementation serially.

## Reproduce

Use Linux x86-64 or WSL with GNU patch, g++, Python 3 and an x86-64 CPU compatible with the released llama libraries. Point the following paths at the checkout, extracted binary runtime, and the `vendor/llama.cpp` tree from the pinned `llama_cpp_python-0.3.36` source archive used by `llm300/build.py`. The runner verifies source-file and shared-library hashes, creates a private temporary build and writes a fresh result file.

```sh
python3 run.py \
  --checkout /path/to/ThPU \
  --release /path/to/ThPU-Runtime \
  --llama /path/to/llama_cpp_python-0.3.36/vendor/llama.cpp \
  --out ./rerun.json
```

## What was exercised

The fixture uses 48 query heads, eight key heads, width 128, five positions (0, 1, 7, 4095, 8191), and seed 314. The patch changes only head-to-address assignment, address bounds, per-address counters and result checks in a disposable source copy. The GGML reference, weights-free synthetic inputs, NeoX pairing, limb multiplication and rounding remain the same.

Both configurations matched all 35,840 reference values; eight nonempty counters summed to the same 880,966 QMUL instructions as four. Zeroing the final address changed 8,960 outputs with four addresses and 4,480 with eight. All changes were in that address's assigned heads. Compare the full counters and raw outcomes in `result.json`. The fixture's historical field `different_bits` counts float elements with differing bit patterns.

This test checks the eight-address operator in isolation. Model weights, multi-worker scheduling, physical tile links, full-model throughput and deployment are outside the measurement.
