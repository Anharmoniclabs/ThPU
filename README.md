# ThPU · AnharmonicLabs software-defined Topological GPU research

## Run the ThPU or inspect the results

[Structured graphics lighting](research/applications/thpu-runtime/compute/graphics/README.md) connects the native Toeplitz FFTW backend and the original two-dimensional Green–Gram solver to the Blender camera and viewport. Run the matched lighting comparison without model weights using `python3 research/applications/thpu-runtime/compute/graphics/run.py`.

The opt-in [180-endpoint CPU fabric](research/applications/thpu-runtime/fabric180/README.md) connects the Blender rasterizer and AI matrix operators to 18 groups of eight compute owners and two controllers. The same scheduler also runs selected draws in the Vulkan and OpenArena adapters. Start it without model weights using `python3 .devcontainer/thpu-cloud.py start --fabric 180`. [Rendered frame, operator checks and timings](research/evidence/fabric180/)

For the Windows OptiPlex, start with the [always-on Blender dispatcher](research/applications/always-on-thpu/README.md) and [local Codex deployment instructions](research/applications/always-on-thpu/LOCAL-CODEX.md). The [offline distribution in this checkout](research/distributions/runtime-offline/README.md) restores the tested graphics and language runtime, including native libraries and the private Mesa display provider.

The [November 4 OptiPlex deployment](research/optiplex-always-on-2026-11-04/README.md) records completed Selftests, two-project viewport navigation, exact pixel controls, a measured bulk-transfer improvement, and the unresolved Blender selection crash. The [earlier local source and findings](research/optiplex-2026-11-03/README.md) are reconciled in this branch too.

The [Grok-1 314B OptiPlex run](research/optiplex-grok314-2026-11-04/README.md) completed two generated tokens through CPU-emulated ThPU Q/K rotary multiplication across all 64 layers. It includes the [Windows launcher](research/applications/thpu-runtime/llm300/README.md), a verified offline bridge, full logits and per-tile evidence. Other model operations remain on the host; the requested full-model CPU baseline was omitted.

The separate [packed matrix backend](research/applications/thpu-runtime/llm300/matrix/README.md) extends that route to layer zero's value projection and gate/up/down expert matrices, with eight logical matrix addresses, persistent workers and a bounded weight cache. The [OptiPlex matrix record](research/optiplex-matrix-2026-11-04/README.md) includes the supplied tile-growth experiments, local operator tests, live matrix audits and full-model score comparisons. This remains CPU emulation and does not establish a whole-model speedup.

[ThPU Local Studio](research/applications/thpu-runtime/llm300/matrix/resident/README.md) adds a local chat/completion frontend and a persistent model worker. Windows sign-in startup loads the model; consecutive requests reuse its model, context allocation, tile workers and packed-weight cache. The checkpoint remains SSD-paged because it exceeds available RAM.

The [native C++/AVX2 ThPU comparison](research/optiplex-compact-live-2026-11-04/README.md) checks four real 314B requests and 1,048,576 exact logits. Median request time was 472.401 s with the earlier ThPU runtime and 451.594 s with compact; the report separates matrix-kernel improvement from whole-request latency.

[ThPU Video Studio](research/applications/thpu-runtime/ltx/README.md) adds LTX-2.3 22B Distilled video generation and shares the chat service's compute slot. The [OptiPlex video record](research/optiplex-ltx-2026-11-04/README.md) includes an actual 17-frame clip, eight consumed ThPU Q5_K query projections, native matrix audits, cancellation/recovery checks and an offline runtime. Model generation took 966.682 seconds on this CPU; this is functional routing evidence, not a GPU or speedup claim.

The [research and application index](research/README.md) connects the original WARP/ThPU studies to runnable CPU-hosted heterogeneous applications. Start with the [stock OpenArena game](research/applications/openarena/AnharmonicLabs_ThPU_OpenArena.ipynb), the [four-tile Vulkan driver](research/applications/vulkan/AnharmonicLabs_ThPU_Vulkan.ipynb), or [Command-R 35B](research/applications/command-r/ThPU_CommandR_Heterogeneous_Inference.ipynb). For the scientific record, see [findings, including failed experiments](research/notes/FINDINGS.md), [original design and predecessor studies](research/heritage/README.md), [journal catalog](research/journals/README.md), [future goals](research/notes/PROJECT_DIRECTION.md), and [raw evidence and verification](research/archive_index/README.md).

The original repository notes below describe the earlier experiments. The dated research index tracks the later software emulator and application builds.

ThPU explores a software-defined topological processing architecture for existing CPUs and laptops, with structural numerical algorithms and experimental hardware/host execution models. WARP is the historical project name retained in earlier experiment filenames. The current work does not yet implement a complete GPU. This repository contains research prototypes, Colab notebooks, raw measurements, and negative results. The CPU service, GPU memory experiments, and CUDA library compatibility demo test different claims.

| Experiment | Result | Reproduce |
|---|---|---|
| Prepared Toeplitz FFT | Median 7.72× over dense CPU for one vector. For 512 columns, 3.07× over dense CPU and 2.28× over a prepared FFT CPU baseline. | [A100 notebook](notebooks/WARP_Toeplitz_Replication.ipynb) · [raw evidence](evidence/toeplitz) |
| Blocked GPU service | At 512 columns, peak PyTorch allocation fell from 168.125 to 56.065 MiB. Median client latency changed from 58.32 to 59.18 ms. | [Runtime journal](notebooks/WARP_Runtime_Journal.ipynb) · [request records](evidence/service) |
| CUDA library compatibility | One compiled client used either NVIDIA libraries on A100 or x86 assembly on CPU. All six vector lengths matched the reference. | [Compatibility notebook](notebooks/WARP_CUDA_ASM_Gate.ipynb) · [native source](src/abi) |
| Audio echo | WARP beat dense and SciPy FFT baselines. Direct evaluation of the four nonzero taps was faster. | [CPU experiment](experiments/audio_echo.py) |
| Torus Green-Gram defect repair | Implicit Green-function Gram setup avoids the full N×k response array. CPU comparisons against explicit Woodbury and sparse LU, with geometry controls and saved evidence. | [Experiment](experiments/torus_green_gram/) |

Download a notebook, open it in Google Colab, select the indicated runtime, then run all cells. The ABI and service notebooks can exercise their CPU paths without an A100. To run the ABI demo locally on Linux x86-64 with AVX/FMA, GCC and NumPy, use `python src/abi/run.py` in a writable checkout. To reproduce the audio example, install NumPy, SciPy and threadpoolctl and run `python experiments/audio_echo.py`. Timings vary with hardware and thread configuration.

Read the [mathematics and results](docs/findings.md) and [exploratory research log](docs/exploratory.md). Measurements apply to the stated operators and test configurations. Whole-model inference, gameplay, and transparent execution of arbitrary CUDA binaries require additional validation.

## Colab CUDA validation journal (ThPU)

The [self-contained CUDA Green-Gram Colab notebook](notebooks/ThPU_CUDA_GreenGram_Journal.ipynb) tests identical complex128 torus systems across CPU sparse LU, CPU Green-Gram, PyTorch CUDA Green-Gram, CUDA explicit Woodbury, and CUDA dense LU. Select a GPU runtime. It saves setup, synchronized solve, transfer, numerical error and hardware metadata to a downloadable journal. The project uses **ThPU** going forward; earlier WARP experiment data remains unchanged for reproducibility.
