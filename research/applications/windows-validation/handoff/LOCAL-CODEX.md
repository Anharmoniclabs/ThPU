# AnharmonicLabs ThPU local handoff

Historical handoff for the Windows Blender 5.2 OptiPlex experiment. The operator reported llvmpipe OpenGL 4.6, 12 QMULs per tile, eight vertices and zero coordinate error. Verify the local report before quoting the run. This page preserves instructions for reproducing that revision.

## Start here

Extract the outer handoff ZIP once. Keep the inner offline ZIP beside `Resume-ThPU.ps1`. From that folder the Inspect action reads a selected report and verifies the renderer, mesh and tile evidence without relaunching Blender:

```powershell
powershell.exe -NoProfile -File .\Resume-ThPU.ps1 -Action Inspect -ReportPath "C:\path\to\report.json"
```

If Windows execution policy blocks the downloaded helper, inspect its contents first and use the process-scoped `-ExecutionPolicy Bypass` option as in the commands below. Use GetSource below to acquire the wider research checkout. Use the following fresh-run command only for an intentional reproduction:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Resume-ThPU.ps1 -Action Run
```

The launcher selects the installed Blender or prompts for its executable. Supply `-BlenderExe "C:\...\blender.exe"` when you know the exact path. `-Action Prepare` stages and verifies the same package without opening a window. The Windows runtime, original C++ sources, Python probe, driver notices, and Linux reference are in the inner archive. On a machine with Zig 0.13.0 installed and on PATH, add `-Rebuild` to Prepare or Run to compile the Windows DLL in a fresh staging directory from those sources. Record which DLL you used.

## Recover the wider development checkout

The Windows package above is distributed separately from the wider research tree. Run the following as a separate operation to fetch the full repo at the recorded revision. For a private repo use the user's existing Git credentials. If a local clone already exists, add `-LocalRepo "C:\path\to\ThPU"` to copy from there. A local clone that contains the pinned revision works offline.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Resume-ThPU.ps1 -Action GetSource
```

Repository: https://github.com/Anharmoniclabs/ThPU
Revision: f21135922a7c0e3bd935ef95088b727478083e31
PR: https://github.com/Anharmoniclabs/ThPU/pull/6

Use `research/README.md` for application entry points, `research/notes/FINDINGS.md` for measured results, `research/notes/PROJECT_DIRECTION.md` for future goals, and `research/journals/README.md` for the experiment record. The application tree covers OpenArena, Freedoom, Vulkan, Neon District, Red Eclipse, image filtering and Command-R. Each application has its own environment and dependencies. The 35B weights and upstream games are separate inputs. Windows Blender is the current run target. Save the actual local paths for both the checkout and the Windows package in your handoff report.

## Expected execution and evidence

Mesa llvmpipe supplies OpenGL and draws the viewport on the CPU. The original ThPU four-tile ISA emulator computes eight mesh vertices. The Blender probe writes the returned coordinates to the cube named `ThPU - four tiles`, checks the evaluated mesh against its reference, and waits for an actual viewport draw. The Linux Blender 5.2.3 reference passed with 12 QMULs per tile. The reported Windows PASS is separate from that reference. Read the local Windows JSON before quoting additional fields.

Capture the exact new run folder printed by Launch.ps1 under `%LOCALAPPDATA%\AnharmonicLabs\ThPU-Blender\runs`. Inspect only the report from that launch. Report the Blender version, OS (`win32`), OpenGL version, renderer (`llvmpipe`), backend, viewport draw flag, per-tile QMULs, evaluated mesh match, max coordinate error, and the launcher time to PASS if present. Leave Blender open for me to orbit the mesh. A launched process alone is insufficient. If running under WSL, launch Windows PowerShell in the logged-in desktop session for this check.

The earlier run stopped while fetching Mesa. The later offline run reported PASS. The offline build uses a bundled driver. If a reproduction fails, read the fresh launcher.log, blender-stderr.log, any blender-stdout.log, and any report.json. Record the failed stage and exact error. Preserve both the passing and failed run folders. Keep changes inside the test workspace and any disposable Blender staging folder.

## When only an earlier download is available

Look in Downloads, the current project, and the prior extraction folders before fetching anything. Either offline ZIP filename may appear. Match SHA-256 `045b98579571f3b32e54c1fce836caecc97b1d22311c386ed0e9d581c3a5776b` (22,381,944 bytes). Extract a validated archive into a fresh folder and run its `Start.cmd` directly if the handoff script is unavailable.

The smaller first-generation ZIP contains the earlier launcher and the original tile sources/DLL. If that is all you have, its launcher accepts the unmodified archive `mesa-llvmpipe-x64-26.2.6.7z` placed beside Start.cmd. Check the release archive SHA-256 `1910245962e3d854589ed11a9a488e84841a01559142fba8b81395271981700b`. The software WGL driver inside has SHA-256 `e833d30337077e5890bf6a7147b7f2d27526b6f4647b32d8c8151fc57860c7f2`. The shipped ThPU DLL has SHA-256 `b04eeff9ebda7191a1775b9f148d83e02ed94ef41b1a9dbe311a96dd6839dd03`. If the verified dependency is absent and blocked, report the exact file to transfer. For the Git version of the launcher, follow the parent README to restore the matching Mesa binary.
