# OptiPlex: ThPU topology, Windows graphics and SSD investigation

This record preserves the November 3, 2026 session against source revision
`f21135922a7c0e3bd935ef95088b727478083e31`. The Windows rasterizer runs the
existing ThPU instruction arithmetic on the CPU and feeds its returned pixels
into Blender. The SSD investigation found no verified user-program execution
interface; neither drive was flashed or formatted.

![Source-derived ThPU structure](topology-review/ThPU-structure.png)

- [Findings, advantages and limits](FINDINGS.md)
- [Interactive structure diagram](topology-review/ThPU-structure.html): download/open locally; GitHub's file viewer does not execute it.
- [Read-only SSD findings and exact document locations](storage/README.md)
- [Windows raster and route results](windows-gfx/runs/20261103T222800.987479Z/report.json)
- [Blender rendering and saved-scene verification](windows-gfx/runs/20261103T222800.987479Z/blender-report.json)
- [Packed Blender scene](windows-gfx/runs/20261103T222800.987479Z/ThPU-GFX.blend)
- [Normal rendered image](windows-gfx/runs/20261103T222800.987479Z/blender-normal.png) / [alternate gains](windows-gfx/runs/20261103T222800.987479Z/blender-alternate.png)
- [Earlier OptiPlex matrix benchmark](metrics/matrix-benchmark.json) and [assessment including the viewport hang](metrics/assessment.json)

## Reproduce the new Windows graphics gate

Use a Windows x64 checkout with LLVM/Clang, Visual Studio C++ build tools,
Python with NumPy, and Blender 5.2 installed. The runner uses the existing
`C:\Program Files\LLVM\bin\clang++.exe` and allows a Blender path override.
It installs no packages or display drivers.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\research\optiplex-2026-11-03\windows-gfx\Run.ps1
# Optional: -BlenderExe 'D:\Applications\Blender\blender.exe'
```

The execution-policy override applies only to this PowerShell process; it does
not change machine or user policy. The runner builds `thpu_gfx.dll`, checks functional topology and raster output,
renders two textures with Cycles CPU, saves the scene and reopens it to check
the packed images. A new timestamped run receives fresh results. Original
recorded reports remain in the dated run directory. `latest.json` selects the
most recent local run. Both `report.json` and `blender-report.json` must pass.

Regenerate the interactive diagram after a passing run:

```powershell
python -B .\research\optiplex-2026-11-03\topology-review\build_view.py
```

The graph comes from the repository's actual `Topology` class. This is a
source-level diagram, not a photographed chip or a placed-and-routed design.

## Preserved earlier Windows checkpoint

`windows-build/` preserves the matrix DLL, original sources, viewport probe,
launcher and Mesa notices. The 58,635,264-byte third-party `mesa/opengl32.dll`
is intentionally not duplicated in Git. Its source/provenance and required
SHA-256 are recorded in [the dependency note](windows-build/DEPENDENCIES.md).
The historical viewport launcher requires that matching DLL. The new
background `windows-gfx/Run.ps1` gate does not need it.

`baseline/` and `metrics/` preserve the earlier startup, numerical, timing and
CPU-render observations. A subsequent Windows application-hang event means
successful startup is not proof of interactive stability.

## Provenance and privacy

Original local files remain intact. Published report paths are normalized;
raw storage serials, WER identifiers, browser profiles, caches, prior `.blend1`
backups and transfer staging files are excluded. The storage report contains
only explicitly selected non-serial identity fields. The packed scene uses a
relative output path. The firmware production utility was never executed.

[Original-file hashes](provenance-original-files.json) record the pre-packaging
inputs. [SHA256SUMS.json](SHA256SUMS.json) hashes the final publication files.
Original reports and regenerated publication artifacts are distinguished in
[publication-validation.json](publication-validation.json).
The relocated rebuild passed the full functional gate but produced a different
DLL hash; byte-reproducible compilation is not established. The original DLL
and its build manifest are retained alongside the original measurements.
