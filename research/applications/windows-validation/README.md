# Windows Blender validation

These two historical tests answer different questions about the four-tile ThPU emulator.

| Start here | Work measured | Evidence |
| --- | --- | --- |
| [OptiPlex geometry probe](optiplex/READ_ME.txt) | The emulator evaluates eight vertex positions. Blender uses the returned mesh and llvmpipe draws its interactive viewport. | [Linux control](optiplex/reference-linux/report.json) and [viewport capture](optiplex/reference-linux/viewport.png). The OptiPlex operator separately reported zero coordinate error and 12 QMULs on each tile. |
| [Whole-viewport ownership check](whole-viewport/READ-ME.txt) | Inspect the candidate's actual Windows OpenGL exports, then compare two visible Workbench poses when the provider qualifies. | [Linux llvmpipe two-pose control](whole-viewport/linux-control.json). The shipped matrix DLL lacks the required WGL exports. An alternate OpenGL provider requires separate testing. |
| [Local Codex reproduction](handoff/LOCAL-CODEX.md) | Inspect a specified Windows report or stage the original, hash-pinned ZIP. | The archived revision remains pinned. This repository edition takes a local report path explicitly. |

The current custom render engine and LLM application paths are in [thpu-runtime](../thpu-runtime/README.md).

## Start from this checkout on Windows

Open PowerShell in this directory. The source checkout includes the historical matrix DLL, its buildable sources and the Mesa notices. For the interactive tests copy the probe to a fresh folder and add the verified Mesa DLL from your existing offline kit or earlier validated Windows installation. Here is the procedure with the extracted graphics-and-language kit:

```powershell
$ErrorActionPreference = 'Stop'
$mesa = 'C:\path\to\ThPU-Runtime\display\mesa\opengl32.dll'
$mesaHash = 'e833d30337077e5890bf6a7147b7f2d27526b6f4647b32d8c8151fc57860c7f2'
$tileHash = 'b04eeff9ebda7191a1775b9f148d83e02ed94ef41b1a9dbe311a96dd6839dd03'
if ((Get-FileHash -LiteralPath $mesa).Hash -ne $mesaHash) { throw 'Mesa SHA-256 mismatch' }
if ((Get-FileHash -LiteralPath '.\optiplex\thpu_matrix.dll').Hash -ne $tileHash) { throw 'Matrix SHA-256 mismatch' }
$probe = Join-Path $env:TEMP ('ThPU-geometry-' + [guid]::NewGuid().ToString('N'))
Copy-Item -LiteralPath '.\optiplex' -Destination $probe -Recurse
$driver = Join-Path $probe 'mesa\opengl32.dll'
Copy-Item -LiteralPath $mesa -Destination $driver
if ((Get-FileHash -LiteralPath $driver).Hash -ne $mesaHash) { throw 'Staged Mesa SHA-256 mismatch' }
& (Join-Path $probe 'Start.cmd')
```

If you have the historical geometry kit already extracted, its driver is at `mesa\opengl32.dll` under that kit. Use that file as `$mesa` above. Keep the corresponding [notices and upstream provenance](optiplex/mesa/PROVENANCE.txt) with the DLL. The checksum applies to both copies. The separate geometry DLL included in this checkout exports the five `otc_matrix_*` symbols. The newer rendering DLL in the graphics-and-language kit has a different ABI.

Run the Windows DLL inspection from the checkout with Python 3.9+. This part can run on a non-Windows host and does not open Blender:

```powershell
py -3 .\whole-viewport\test_viewport.py --build .\optiplex --inspect-only
```

For the live Windows control, run the following from the same PowerShell session after staging the kit, using the interactive Windows desktop:

```powershell
py -3 .\whole-viewport\test_viewport.py --build "$probe"
```

The matrix DLL yields `NO_OPENGL_VIEWPORT_PROVIDER`. Inspect the separate `mesa_control` status and any `test_error` in the generated verdict. The test writes fresh results under the local user's application data. Record an alternate provider and its trusted digest explicitly as described in the test instructions.

## Original artifacts

| Original ZIP | SHA-256 |
| --- | --- |
| `ThPU_OptiPlex_Blender_52_Offline.zip` | `045b98579571f3b32e54c1fce836caecc97b1d22311c386ed0e9d581c3a5776b` |
| `ThPU_Local_Codex_Handoff.zip` (original helper plus the same geometry ZIP) | `83a967c1567c7e058d448c77106c22d6b32be8465422af68a9f164f27e8be287` |
| `ThPU_Whole_Viewport_Test.zip` | `707e69c687f8d3c9e5b41fb708f2792cfd85c7aa7ebb81986d7dcd9cb1438919` |
| `AnharmonicLabs_ThPU_Graphics_and_Language_Runtime.zip` (also contains the compatible Mesa DLL) | `4885fb3b6f1318adfee6092ae91e6a336653a6c224a28d0283edde11da2f0bb5` |

The geometry and ownership tools here retain the bytes of the original archive members. The Mesa DLL is shared through the existing kits. The handoff instructions and helper omit the originating workstation's private run directory and ask for the operator's report explicitly. The geometry probe supports a source rebuild using the [native build notes](optiplex/src/BUILD.md).
