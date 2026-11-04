# Always-on ThPU on the Windows OptiPlex

This dispatcher starts at sign-in and accepts Blender camera renders, interactive viewport jobs, and CPU Toeplitz FFT audio jobs from the current Windows user. Graphics jobs launch Blender and run the four-tile CPU emulator inside that Blender process. Audio jobs use a separate Python worker and execute no tile instructions. The dispatcher records job state and owns the queue. Windows applications outside this path continue to select their own backend.

## Install from the research branch

Use a stable, full checkout of the branch containing this directory and run the following in Windows PowerShell **at the repository root**. The bundled binary parts restore the offline kit, including the native raster DLL and the known working Mesa DLL. Python checks the original ZIP hash and checks each extracted file against that ZIP. An existing, matching full ZIP can also be supplied with `--archive`.

```powershell
$ErrorActionPreference = 'Stop'
$thpu = (Resolve-Path '.\research\applications\always-on-thpu').Path
$py = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
$runtime = & $py (Join-Path $thpu 'prepare_runtime.py')
if ($LASTEXITCODE -ne 0 -or -not $runtime) { throw 'Offline runtime preparation failed.' }
$manager = Join-Path $thpu 'windows\Manage-ThPU.ps1'
& $manager Install -Runtime $runtime -Python $py
& $manager Selftest
& $manager Status
```

`Install` starts the worker and registers a shortcut in the current user's Startup folder. Use `-Blender` on Install to specify a nonstandard Blender 5.2 executable. Keep the checkout and the runtime at their installed paths. `Selftest` returns a **queued job ID**. Poll `& $manager Status -JobId '<job ID>'` until the job enters `passed` or `failed`. A running worker alone says nothing about rendering. Each completed camera job has its own `frame.png`, `frame.png.json` and `blender.log` in the directory named by Status. Selftest checks the native frame hash against the released Suzanne scene, its dimensions, geometry and work on all four tiles. An unexpected hash stays visible as a failure for investigation.

## Use it

```powershell
& $manager Viewport                        # Interactive lab scene in a separate window
& $manager Viewport -Scene 'D:\Scenes\my-mesh.blend'
& $manager Render -Scene 'D:\Scenes\my-mesh.blend'
& $manager Status
& $manager Stop                            # Drain active work; keep pending jobs
& $manager Start
& $manager Uninstall                       # Remove sign-in registration and request a stop
```

The example project path is a placeholder. A managed Blender window selects `THPU_RASTER` and Rendered shading for mesh scenes. Open another mesh `.blend` in that same window to continue using it. Inspect that job's `view.json` for the file generation, the latest native viewport frame and per-tile counts. Orbiting can change the pixel hash without changing the number of vertices. The sign-in worker is idle between jobs. Existing Blender windows keep their existing backend. Closing a managed window allows another queued viewport to launch.

## What goes through the tiles

For audio processing, see [CPU Toeplitz FFT](../thpu-runtime/toeplitz/README.md).
`& $manager ToeplitzFilter -InputPath '.\clip.mp4' -BlockSamples 4096 -Threads 1`
queues the archived causal echo filter and preserves the original clip. Poll
`Status -JobId` for completion. The job directory contains `filtered.wav`,
`filtered.mp4` when the input has video, and numerical/benchmark receipts.
The optional `-FilterPath` accepts JSON with actual FIR coefficients.

| Work | Current owner |
| --- | --- |
| Selected vertex projection, edge setup, visible color and supported texture modulation products | Four CPU-emulated ThPU tiles in the custom Blender engine |
| Scene evaluation, clipping, coverage stepping, depth tests, texture lookups and frame assembly | Blender and the host raster code |
| Window context, UI and presentation on the OptiPlex | Blender and the privately staged Mesa software display provider |
| Other applications and APIs | Each needs a compatible backend or an explicit application adapter. The existing game adapters have their own entry points. |

The renderer targets opaque meshes with its documented material subset. Scene lights, arbitrary shader graphs, volumes, Cycles, video and ray tracing are outside that scope. Pixel parity against a reference using the same supported semantics and whole-application timing are separate measurements. Read the [renderer](../thpu-runtime/blender/README.md), [runtime distribution](../../distributions/runtime-offline/README.md), [original Windows tests](../windows-validation/README.md) and [local-agent handoff](LOCAL-CODEX.md).
