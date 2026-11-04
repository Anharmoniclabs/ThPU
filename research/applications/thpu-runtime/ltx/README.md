# Local LTX video studio

LTX-2.3 22B Distilled Q4_K_M with a Gemma 3 12B QAT text encoder, an eight-step Euler schedule, a persistent native CPU worker, and a local browser interface at `http://127.0.0.1:8742`. Windows sign-in startup and worker recovery use the same per-user pattern as the Grok studio. Both services share a generation lock, so only one heavy inference request runs at a time. Existing graphics and ComfyUI installations are separate.

## What ThPU computes

The adapter replaces `transformer_blocks.0.attn1.to_q.weight` multiplication with the existing native ThPU `Lane`/`Pool` implementation and AVX2 QMUL execution. Eight logical tiles own output-row ranges. Quantized Q4_K/Q5_K weights and Q8_K activations feed the tile engine, and the returned products construct the query projection consumed by LTX attention. Each invocation records shape, time and work for all eight tiles. The first invocation of every request is independently compared with the pinned native GGML matrix operation; nonfinite results or relative L2 error above `1e-5` fail the worker. The comparison is an operator audit, not a claim of identical final video pixels.

This is software running on the OptiPlex CPU. Prompt encoding, other transformer layers and projections, attention, sampling, video/audio VAE decoding and MP4 encoding remain in native host code. This release makes no GPU, SSD-controller, full-model offload or speedup claim. More logical tiles do not add physical compute capacity.


## Opt-in 180-endpoint matrix layout

The updated native library accepts `THPU_FABRIC=180` at process start. This gives the same selected query projection 144 row owners, 36 four-address arithmetic banks and 18 pairs of dispatch/completion controllers. The 8-owner path remains the default. Set `THPU_WORKERS=1` through `4` for either matrix layout (default 3). The parent diffusion graph retains its independently configured CPU thread count. Rebuild from this checkout: the original published video runtime predates the 180-endpoint profile. No model weights are needed for either test below.

```sh
THPU_FABRIC=180 THPU_WORKERS=3 /path/to/new-build/bin/thpu-ltx-matrix-test
python3 benchmark_fabric180.py --bin /path/to/new-build/bin/thpu-ltx-matrix-test --out results/ltx-180.json
```

Run the native test in a fresh results folder. The expanded suite checks Q4_K/Q5_K, uneven row partitions, legitimate idle owners when there are fewer than 144 rows, total/per-owner arithmetic, and an isolated fault on owner 143. The comparator also uses the unchanged native GGML operation as oracle and saves paired callback/graph timing samples at one and three workers. Logged bytes refer to weight buffer size, copied packed weights, activation packing and the output write; no cache-line or physical-bus measurement is inferred. In the optional live worker, the ready event reports its actual compute count and the job's native receipt includes every owner. The published 17-frame video was produced by the original eight-owner worker.

## Install on the OptiPlex

The model files total approximately 24.1 GiB and are kept on E:, outside Git. `models.json` pins every upstream revision, size and SHA-256. The downloader resumes independent ranges and verifies each complete file. Read the upstream LTX and Gemma model terms before using or redistributing their weights.

```powershell
$video = 'research/applications/thpu-runtime/ltx'
py -3.12 -B "$video/download.py" --help
py -3.12 -B "$video/download.py" --out 'E:\AI-Models\LTX\ThPU-LTX-2.3-22B'
```

Restore the checked Linux AVX2/FMA engine from Git in Ubuntu WSL. The destination must be new; existing runtimes are never overwritten. FFmpeg and the matching Ubuntu C++ runtime libraries must already be installed. The archive excludes model weights and user output.

```bash
python3 -B research/applications/thpu-runtime/ltx/package.py restore \
  --release research/distributions/ltx-native-runtime/release.json \
  --out "$HOME/.local/share/thpu-ltx-v1/installed"
```

```powershell
& "$video/Manage-Video.ps1" Install -Runtime '/home/anharoniclabs/.local/share/thpu-ltx-v1/installed/bin'
& "$video/Manage-Video.ps1" Status
```

Open the **ThPU Video Studio** desktop shortcut or the loopback URL. Start at 256×256 with 9 or 17 frames. This CPU can take a long time; the application reports actual job timing. All clips use 24 fps and eight denoising steps. Closing the browser leaves the native worker available. The model context stays open, while memory-mapped weight pages are managed by the OS; “ready” does not mean every weight page is physically resident in RAM. Windows must remain signed in and awake. The next normal Windows sign-in must be observed separately before claiming that sign-in test passed.

`Manage-Video.ps1 Stop`, `Start`, and `Uninstall` control only this video service. Uninstall removes its shortcuts and stops it; downloaded weights and generated clips remain. Do not terminate or reconfigure unrelated Blender, Grok, ComfyUI, WSL or graphics processes.

## Build and test

`build.py` requires the full stable-diffusion.cpp checkout at `984eb0686cbf5b7fc4f0063d9e0b1fb38d5c4f82` with GGML at `ccb88f810be05bccc9621e706354611ccc2462c7`. It validates the known local patch, compiles two jobs at a time and records native binary/source hashes. It neither commits nor publishes the upstream checkout. Build dependencies are CMake, Ninja and a C++17 compiler with AVX2/FMA support.

```bash
python3 -B research/applications/thpu-runtime/ltx/build.py --source /path/to/stable-diffusion.cpp --build /path/to/build
mkdir /path/to/new-matrix-evidence && cd /path/to/new-matrix-evidence
/path/to/build/bin/thpu-ltx-matrix-test
```

The native test compares six real Q4_K/Q5_K matrices against GGML and then deliberately zeros one tile's returns; changed output is required. `test_server.py` checks request bounds, cross-service exclusion, attribution, recovery and local HTTP/media access without loading any model. `browser_test.py --out NEW_DIRECTORY` is opt-in: it submits a real 17-frame video, waits for completion, checks playback/download and captures desktop/mobile views. It requires Playwright with Microsoft Edge. `--resume JOB_ID` attaches to an already submitted test job.

Generated artifacts live under `E:\AI-Models\LTX\ThPU-LTX-results`: each request has a JSON receipt and a directory containing raw RGB/audio, MP4, poster, native metadata and `tiles.jsonl`. Worker logs and event streams are stored in separate `worker-*` directories. Prompts remain local unless the owner explicitly publishes selected evidence.

Reference documentation: [native LTX integration](https://github.com/leejet/stable-diffusion.cpp/blob/984eb0686cbf5b7fc4f0063d9e0b1fb38d5c4f82/docs/ltx2.md), [Lightricks LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3), [quantized checkpoints](https://huggingface.co/unsloth/LTX-2.3-GGUF), and [official distilled schedules](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-pipelines/src/ltx_pipelines/utils/constants.py).
