# Command-R 35B on the four CPU-hosted ThPU tiles

From the extracted release root in Ubuntu 24.04 x86-64 or WSL2 Ubuntu:

```sh
python3 thpu.py chat35 --model "/path/to/c4ai-command-r-v01-Q2_K.gguf" \
  --prompt "Name the first four months of the year, separated by commas." \
  --max-tokens 16 --compare
```

`python3 llm/run.py` accepts the same arguments directly. Use a free prompt and
1–256 scored positions, including a possible end-of-generation token. The
runner uses the Command-R user/assistant chat template, a bounded 1,024-token
prompt-plus-reply context, and independent greedy generation for each backend.
No answer, score vector, or generated token sequence is supplied to the model.
The original GGUF lacks pretokenizer metadata and llama.cpp emits a quality
warning retained in runtime.log. The comparisons control for that artifact
by using the same checkpoint, template and tokenizer settings.

### Precision options

* **limb (default)** computes all four scalar products in each Q/K rotary pair
  on the pre-existing four-address ThPU functional ISA emulator. Finite FP32
  significands are split into base-128 limbs. QMUL instructions return exact
  small integer products; their shifts reconstruct the original magnitudes. The
  host restores signs/exponents, computes sin/cos, and performs the final
  recombination/rounding with the pinned CPU build's multiply-add ordering.
  Instructions are issued for nonzero limb pairs. Heads use tile `head % 4`.
  No Q15 scaling pass is necessary. Byte identity of logits is checked on
  each measured prompt; no claim of universal IEEE equivalence is made.
* **q15** uses four instances of the Verilated SystemVerilog compute tile for
  the four products and two sums/differences of each rotary pair. An integer
  reference validates each returned result, saturation flag, and retired cycle.
  Use `--precision q15 --scale-width 2` for per-pair scaling or 128 for per-head
  scaling. Tile precision affects the final logits even when the top token agrees.

Both modes return their actual output to the running model graph. At each
score position both Q and K across all 40 layers must return the full expected
number of pairs, or decoding fails. Four tile instances are stepped on the
host CPU; the code does not time four physically parallel cores. Dense
projections, embedding, attention outside RoPE, normalization, output
projection, and generation control run on the native CPU backend. The model
parameter count validated on load is 34,980,831,232. No graphics card needed.

The full per-step, per-layer and raw-score hash comparisons are in
`evidence/command-r-report.json`. Across five prompts, all 30 scored positions
had byte-identical native and limb score vectors: 7,680,000 FP32 values. These
runs retired 1,957,160,255 functional QMULs. Three ended at EOG; the science and
Python samples hit the eight-position test budget and are intentionally partial.
Independent unit checks reconstructed 4,196 finite FP32 products exactly from
tile-returned limbs, including subnormal and signed-zero cases.

The capital and months prompts both stopped
on the model's EOG and produced `Paris.` and `January, February, March, April`.
All 11 positions across those two prompts matched native CPU byte for byte
in limb mode; Q15 had the same greedy token IDs with score-vector drift. For
the months prompt the total model evaluation was 48.11 s native, 55.79 s
limb, and 62.70 s Q15. These are single observations on an AMD EPYC host.

### Checkpoint and host

The model weights are separate. Reuse the exact 13,817,386,816-byte Command-R
Q2_K checkpoint, or pass `--download-model` instead of `--model` to request
a resumable download to `~/.cache/thpu-command-r`. A SHA-256 check is made
before decoding. The cache and run-output directories can be set with
`--cache` and `--out`. Allow at least 15 GB of disk for model download and
additional run space. For the 64 GB OptiPlex keep the model on the Linux
filesystem if possible; memory mapping on a memory-limited host may stream
weights from disk and become slow. Default host thread count is at most 4.

Checkpoint SHA-256: `7a1cc81d5f8cd99b11ed92ce1a70dfca257e81f8ace7b391f5a033b4c227a779`.
The pinned quantization is bartowski/c4ai-command-r-v01-GGUF revision
`7ff1d6d10321b0219c9816e716e46354920792d4`. Its model card lists
CC-BY-NC-4.0. Consult the checkpoint and original model terms for use.

### Measurement

Every run writes `report.json`, the prompt, replies, per-step TSV (timing,
tokens, four instruction counts), and per-layer/per-step Q/K coverage.
Add `--compare` to evaluate the native backend in a fresh process; add
`--keep-scores` to retain full little-endian FP32 vector dumps. Allow roughly
1.024 MB of temporary disk per scored position per backend. If output
histories diverge, logit drift is compared only while their input prefixes
are identical. Prefill and decode timing includes llama_decode + sync and
excludes setup, checksum, disk score writes and text formatting. These are
single-host observations, not a hardware speedup or a full QA corpus.

### Source build

The prebuilt Linux x86-64 binaries use AVX2, F16C and FMA, system libgomp,
and a recent glibc/libstdc++ (built on Ubuntu 24.04). The working binary set
is isolated under bin/lib and its bundled shared dependencies are loaded
with an explicit process-local library path. For a rebuild use Python 3.12+
with pip, curl, cmake, make and g++ on Linux x86-64:

```sh
python3 llm/build.py --out "$PWD/build-cache"
python3 llm/run.py --runtime "/path/printed/by/build/runtime" --model "/path/to/model.gguf" --prompt "Hello!"
```

The build obtains the SHA-256-pinned llama-cpp-python 0.3.36 source and applies
the existing small Q/K dispatch patch. Use `--archive` to provide the exact
upstream tarball offline. `tile/build_tile.py` verifies the original ThPU RTL
and ABI source blob IDs and uses a pinned Verilator build (supply its
manylinux wheel with THPU_VERILATOR_WHEEL for offline use). The functional
tile interpreter comes from the same OpenArena/Blender path as the graphics
tests. Existing source headers and dependency notices are preserved. The
linked Verilator runtime sources are from Verilator 5.38, © Wilson Snyder;
its runtime permits LGPL-3.0-only or Artistic-2.0. llama.cpp uses the MIT
license. See licenses/. No new blanket license is assigned to project files.
