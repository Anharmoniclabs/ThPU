# Windows ThPU graphics dispatcher

This worker stays available after the current user signs in and accepts Blender jobs through a local SQLite queue. It starts a private Blender process for each submitted project. One interactive session and one camera render can run concurrently. Other jobs wait on disk. The worker waits for work when idle. The native four-tile code executes on the CPU. Blender uses Mesa llvmpipe in its private process for the window and OpenGL presentation.

## Start on the OptiPlex

Keep this checkout and the extracted complete ThPU runtime in stable directories. The runtime contains `thpu.py`, `open_in_blender.py`, `gfx/bin/thpu_scene.dll`, and `blender/demo/thpu-lab-demo.blend`. Use the verified runtime bundle with its offline Windows Mesa DLL. From this directory in a normal PowerShell window, set the path on the first line to the extracted runtime and run the following.

```powershell
$runtime = (Resolve-Path 'C:\path\to\extracted\ThPU-runtime').Path
.\Manage-ThPU.ps1 Install -Runtime $runtime
.\Manage-ThPU.ps1 Selftest
.\Manage-ThPU.ps1 Status
```

`Install` explicitly creates a shortcut in the current user's Startup folder and starts the worker now. It defaults to the installed Blender 5.2 executable and recognizes the OptiPlex Python 3.12 installation. To supply alternate executables, pass `-Blender` and `-Python` with their full paths on the install command. The checkout and runtime stay in place. Install a new version only after finishing active jobs.

```powershell
.\Manage-ThPU.ps1 Viewport                           # Opens the four-tile lab scene.
.\Manage-ThPU.ps1 Viewport -Scene 'D:\Scenes\mine.blend'
.\Manage-ThPU.ps1 Render -Scene 'D:\Scenes\mine.blend'
.\Manage-ThPU.ps1 Status -JobId 'paste-job-id-here'
.\Manage-ThPU.ps1 Stop                               # Drains active work.
.\Manage-ThPU.ps1 Start                              # Resumes the queue.
.\Manage-ThPU.ps1 Uninstall                          # Removes sign-in startup and drains.
```

## What to inspect

The `directory` in a job's status points under `%LOCALAPPDATA%\AnharmonicLabs\ThPU-AlwaysOn\jobs\`. Camera jobs produce `frame.png`, `frame.png.json`, and `blender.log`. The self-test requires the released calibration frame's dimensions, mesh counts, raw RGBA hash, and completed work and color writes on all four tiles. Ordinary camera renders record each scene's own result.

For interactive work inspect `view.json` while Blender is open. Look for the current filename and generation, `selected_engine` equal to `THPU_RASTER`, `last_native_frame.kind` equal to `viewport`, and `last_native_frame.native.tiles` counters. Opening another project in the same managed Blender window starts a fresh generation. On normal close the dispatcher checks the latest native viewport receipt. A closed session that lacks that evidence is marked failed. Camera and viewport hashes refer to the native RGBA buffer before display color conversion.

A standard Blender window launched elsewhere uses its own settings. Other graphics APIs and applications need their own integration. Blender handles its UI, dependency graph and mesh extraction. Inside the custom rasterizer the tiles calculate projection, edge and visible color products. Host code clips triangles, tests depth, samples textures and assembles the frame. Inspect `surfaces.display_fallback_triangles` for material fallbacks.

## Stop, recover, and reproduce

Stop waits for active renders and open viewports to finish and preserves queued jobs. Close the managed Blender window to release its interactive slot. Uninstall keeps the queue and evidence. An unclean worker exit marks previously running jobs `interrupted` on the next start. Inspect the job's output and any surviving Blender process before submitting it again.

For an offline queue inspection, a foreground worker, or cancelling a queued job:

```powershell
python .\thpu_service.py status
python .\thpu_service.py serve
python .\thpu_service.py cancel 'paste-queued-job-id-here'
```

`python -B -m unittest discover -s .` runs the queue regression tests from this directory. The Linux Blender/Xvfb integration result is in [dispatcher-linux.json](evidence/dispatcher-linux.json). It records the camera calibration and an interactive frame from concurrent jobs. The OptiPlex acceptance step is to run the self-test and a viewport job, sign out and back in after closing the viewport, and verify that Status shows a fresh running worker and that a new submitted job completes.
