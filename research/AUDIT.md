# ThPU research and evidence guide

Use this page to locate the implementation behind a claim, the run that tested it and the limits of that run. Start at the [repository front page](../README.md) for installation. The [research catalog](README.md) contains additional experiments and application entry points.

## 1. From structural algorithms to an application runtime

| Research question | Implementation or method | What to audit |
| --- | --- | --- |
| When does exploiting regular grids and repairing a few edges pay? | [Green–Gram solver](green-gram/README.md), [boundary conditions](green-gram/TOPOLOGIES.md), [earlier torus experiment](../experiments/torus_green_gram/README.md) | [CPU profile and raw timings](green-gram/benchmarks/profiles/), [T4 runs and conditioning](evidence/green-gram-t4/). Read setup and reuse clocks separately. |
| When does a Toeplitz product improve an actual consumer? | [Original replication](heritage/toeplitz-replication/), [native compute library](applications/thpu-runtime/compute/README.md) | [Resident RFT ablation](optiplex-rft-engine-2026-11-04/README.md), [audio deployment and inference audit](optiplex-toeplitz-audio-2026-11-04/README.md). The faster complete RFT variant also changed its accumulator. |
| Does routing data differently reduce work or traffic? | [Early ISA and fabric design](heritage/tile-isa-v0.1/), [180-endpoint scheduler](applications/thpu-runtime/fabric180/README.md) | [Matched neighbor exchange](evidence/routing-rope/), [180-endpoint outputs and timings](evidence/fabric180/README.md). RTL cycles, logical endpoint counts and host wall time measure different things. |
| Do Blender and games consume returned tile results? | [Blender engine](applications/thpu-runtime/blender/), [Vulkan driver](applications/vulkan/README.md), [OpenArena](applications/openarena/README.md) | [Rendering and perturbation controls](evidence/fabric180/), [stock-game capture archive](applications/openarena-captures/README.md), [Freedoom replay](applications/freedoom/evidence/report.json). Check which stages still run in Mesa or host code. |
| Does the structural solver improve a graphics pass? | [Lighting equations, modes and commands](applications/thpu-runtime/compute/graphics/README.md) | [4K jungle per-frame records](evidence/structured-graphics/jungle-4k.json), [horizontal-only ablation](evidence/structured-graphics/jungle-streak-4k.json), [installed Suzanne test](evidence/structured-graphics/suzanne-installed.json). Compare like-for-like lighting before interpreting whole-frame time. |
| Can tile arithmetic enter real inference without changing the result? | [Command-R bridge](applications/command-r/), [Grok routing and build](applications/thpu-runtime/llm300/README.md) | [3B operator](evidence/device-3b/), [35B live run](evidence/command-r-live/), [five-prompt holdout](evidence/command-r-five-prompts/), [314B full run](optiplex-grok314-2026-11-04/README.md), [matrix route](optiplex-matrix-2026-11-04/README.md). Match logits and token histories as well as decoded text. |
| What changed in the resident and optimized Grok engine? | [Resident runtime](applications/thpu-runtime/llm300/matrix/resident/README.md) | [Resident service](optiplex-resident-2026-11-04/README.md), [compact operators](optiplex-compact-2026-11-04/README.md), [four full requests](optiplex-compact-live-2026-11-04/README.md). Both sides of the last comparison used ThPU. |
| What did the video model execute? | [LTX worker and model recipe](applications/thpu-runtime/ltx/README.md) | [Actual 17-frame clip and stage timings](optiplex-ltx-2026-11-04/README.md), [180-profile matrix checks](evidence/fabric180/ltx/benchmark.json). The published full clip used the eight-owner path. |
| What ran on a desktop or in hardware? | [Windows launcher](applications/always-on-thpu/README.md), [RTL and functional references](../hardware/topogpu/README.md) | [OptiPlex deployment](optiplex-always-on-2026-11-04/README.md), [selection investigation](optiplex-selection-2026-11-04/README.md), [earlier Windows research and storage investigation](optiplex-2026-11-03/README.md), [hardware report](applications/vulkan/evidence/hardware.json). Synthesis, functional emulation and physical execution require different evidence. |

**Shared native tile engine.** The [ABI and dispatch rules](applications/thpu-runtime/fabric180/STRUCTURED.md) and [matched native benchmark](evidence/shared-structured/benchmark.json) document reusable FP64 structured execution below the application layer. Distinguish the previous serial-adapter comparison from the three-worker C++/ASM comparison.

## 2. Verify archived claims without downloading model weights

Run from the repository root. These scripts inspect the committed artifacts. A successful verification checks the saved evidence; a fresh performance replication requires the hardware and protocol in the corresponding report.

```bash
python3 research/optiplex-grok314-2026-11-04/verify_evidence.py
python3 research/optiplex-compact-live-2026-11-04/verify_evidence.py
python3 research/optiplex-ltx-2026-11-04/verify_evidence.py
python3 research/optiplex-rft-engine-2026-11-04/verify_evidence.py
```

For a live model-free comparison after Codespace startup, run `python3 research/applications/thpu-runtime/compute/graphics/run.py`. It renders the same camera with the effect disabled, the structured solver, and the CPU lighting control.

## 3. Where the records live

- [Historical source and provenance](heritage/README.md), [original and curated journals](journals/README.md), and the [standalone CUDA journal](../notebooks/ThPU_CUDA_GreenGram_Journal.ipynb) document the WARP-to-ThPU lineage. The older [root notebooks](../notebooks/) and [experiments](../experiments/) have their own evidence paths.
- [Experiments and failures](notes/FINDINGS.md), [early evidence inventory](evidence/INDEX.json), and the [raw-result archive](archive_index/README.md) cover initial devices, routing, precision, memory and placement. The [failure isolation runs](evidence/failure-isolation-t4/) and [incomplete precision run](evidence/topology-precision-incomplete/) retain negative results.
- [Application source](applications/), [runtime distributions](distributions/), and dated `research/optiplex-*/` directories serve different purposes. Run using the application or distribution instructions. Cite the dated report and its machine-readable output when discussing a measurement.
- [Project direction](notes/PROJECT_DIRECTION.md) records goals and open questions. [Reconciliation history](../docs/branch-history.md) explains where former branch work landed. A historical notebook or proposed device specification alone is insufficient evidence for a current deployment claim.
