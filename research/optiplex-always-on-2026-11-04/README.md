# OptiPlex always-on deployment, 2026-11-04

The per-user dispatcher is installed and running on the normal Windows desktop. Both the pinned release and the development runtime completed Selftest. The managed-window review rendered and orbited the lab, opened a second mesh project in that same process, and orbited it with fresh native viewport receipts. A separate camera job completed while a managed viewport stayed open.

**Interactive selection is not stable:** a click reached Blender's GPU selection path and crashed. Scripted navigation and camera rendering passed; they do not establish that general interactive editing is safe. Next-normal-sign-in verification is installed but has not happened yet. No logout or reboot was forced.

## Deployment and evidence

- Full separate Git checkout started at `e5253db2b4d9240e0bfafa4ee19fbef3fb5e8fe7`, branch `codex/neon-district-runtime`. The prior OptiPlex checkout was preserved.
- Offline archive SHA-256: `4885fb3b6f1318adfee6092ae91e6a336653a6c224a28d0283edde11da2f0bb5`. All original extracted files were verified; the released runtime remains intact.
- Windows Python 3.12.10; Blender 5.2.3 LTS, build `e13b728c6880`. The existing private Mesa provider is staged only for launched Blender processes. No system graphics-driver installation or SSD firmware operation occurred.
- Development runtime `dev-e5253db-bulk-pass-v1`: the Combined-pass transfer and bounded Windows staging-cleanup retry are the only runtime source overrides. Native libraries are unchanged. Hashes and provenance are in [summary.json](summary.json); reproduce with `prepare_development.py --release <verified-runtime> --out <new-runtime>`.
- [dispatcher.json](dispatcher.json) records job completion, worker identity and heartbeat. [viewport-review.json](viewport-review.json) records Blender PID 1020, file generations `2,2,3,3`, both orbits and native hashes. The initial failed orbit check remains in `viewport-review-attempt1.json`.
- The final managed window was reopened on the second project without the opt-in QA hook. The dispatcher is idle between jobs; it does not imply continuous GPU utilization.

![Lab camera render](development-selftest-frame.png)

![Second mesh camera render](second-camera-frame.png)

Per-tile work for these camera frames (tile order 0,1,2,3):

| Project | Projection QMULs | Raster QMUL completions | Color writes |
|---|---|---|---|
| Lab, 960×640 | 349950, 350501, 358017, 357759 | 2739582, 2230806, 2776448, 3528887 | 504713, 447552, 601758, 677040 |
| Second mesh, 640×480 | 39662, 49904, 49736, 50224 | 122816, 241728, 207004, 282912 | 19179, 14335, 29888, 17464 |

These count emulated instructions and writes, including overdraw, not unique visible pixels or physical GPU cycles. The [lab orbit](lab-after-orbit.png) and [second-project orbit](second-after-orbit.png) have separate viewport receipts; camera receipts were never substituted for viewport evidence.

## Measured improvement

The representative scene is the packaged lab: 960×640, saved camera and frame, 11,044 evaluated vertices, 20,304 input triangles, opaque untextured supported surfaces, no display-material fallbacks. Compositing and sequencing were disabled for both comparisons. Lights, arbitrary shader graphs, volumes and ray tracing are outside this renderer's supported scope. Camera matrix and exact frame numbers are in the transfer profiles.

The largest uncovered host stage was assigning a two-dimensional NumPy sequence to Blender's Combined render pass. The change uses `rect.foreach_set(linear.ravel())`, supplying a contiguous float buffer. It does not move extra arithmetic onto the tile engine.

| Measurement | Released sequence assignment | Bulk transfer |
|---|---:|---:|
| Actual runtime warm camera render, median of 7 after one warmup | 1894.480 ms | 332.294 ms |
| Instrumented Combined transfer, median of 5 | 1545.683 ms | 0.840 ms |
| Instrumented color conversion | 5.780 ms | 5.371 ms |
| Profile-process peak working set before controls | 357,752,832 bytes | 281,972,736 bytes |
| Separate confirmation harness: staging/setup | 8411.465 ms | 9758.596 ms |
| Harness total before cleanup, including startup + 8 renders + exit | 30487.687 ms | 24136.881 ms |

The warm application render improved **5.70×** in this scene. The harness total covers eight renders, not a single cold render, and staging fluctuates. Interactive viewport frame rate was not measured and is not inferred from these camera numbers. Timings are sequential runs on this PC, not a claim of universal speedup or physical ThPU hardware acceleration.

Before/after PNG pixels match exactly. All measured native frame hashes match the released reference. Reading the actual Combined pass back also matched the native float buffer exactly. The host same-operator raster reference changed zero pixels; it retained the same projection route. Perturbing tile 0 changed 153,600 pixels. The controls and per-stage samples are in `transfer-sequence.json`, `transfer-bulk.json`, `released-confirm.json` and `development-confirm.json`.

The four-address CPU implementation of ThPU handled selected nontrivial vertex-projection products, fixed-point raster edge products, and visible color/light QMULs. Supported textured workloads can route color/texel modulation too; these two scenes had zero texture samples. Blender/host code handled mesh evaluation, matrix assembly and exact exponent shortcuts, clipping, lighting setup, coverage stepping, depth tests, texture lookup, frame assembly, conversion, Combined-pass transfer and presentation through Mesa. There was no SSD-controller execution, new native arithmetic kernel, or general Windows graphics driver.

## Failures and limits

The [selection crash](selection-crash.txt) was `EXCEPTION_ACCESS_VIOLATION`, reading address `0x8`, through `GPU_texture_extend_mode`, `VolumeModule`, `DRW_draw_select_loop`, and `view3d_select_exec`. At the exact Blender commit, [draw_volume.cc lines 69–72](https://github.com/blender/blender/blob/e13b728c6880/source/blender/draw/intern/draw_volume.cc#L69) create two tiny 3D textures and immediately set their extend modes. A missing texture is consistent with this stack, but the allocation failure's cause is unverified. This is not proof that Mesa alone caused it. Coordinate-based automation may have triggered selection. The reported crashed test process alone was cleaned up; no unrelated Blender window was closed. The issue is unresolved and is not hidden by the passing scripted navigation test.

One later camera job produced its PNG and native receipt, then failed on Windows denying immediate removal of its staged `blender.exe`. The development launcher now retries only `PermissionError` for up to ten seconds on its verified temporary directory. Other cleanup errors still fail. The rerun passed; the original failed job is preserved in the evidence. The early background log's unavailable-engine message occurs while loading a saved custom-engine project before registration; subsequent registration and verified rendering completed.

The initial sandbox extraction inherited owner-only temporary-directory permissions. The working release was restored in the normal user's context, and inherited access was restored only on task-owned runtime/state directories. No global permission or execution-policy change was made.

## Next sign-in and lifecycle

`windows/Install-SignInCheck.ps1` installed a second per-user Startup shortcut. Its request stores the current Windows authentication ID **locally**. `verify_signin.py` refuses to treat a same-session worker restart as sign-in; the live same-session probe returned `deferred` without submitting a job. At the next different Windows logon, it waits for a fresh dispatcher heartbeat, submits Selftest, waits for completion, and writes `%LOCALAPPDATA%\AnharmonicLabs\ThPU-AlwaysOn\next-signin-result.json`. Authentication IDs are not in this repository. The verifier is one-shot after completion. This future result is pending, not a claimed pass.

Use `Manage-ThPU.ps1 Status`, `Stop`, `Start`, or `Uninstall`. Stop drains active jobs, including an open managed viewport. Uninstall removes owned dispatcher and verifier shortcuts while preserving evidence. Revert to the immutable release by draining jobs first, then `Install -Runtime <verified-release>`; no firmware recovery is involved.

## Reconciliation and checks

The earlier source/results tree from commit `ab041d3fae6984aca3cdcb4e1f449ccd10cb6d64` is imported under [research/optiplex-2026-11-03](../optiplex-2026-11-03/README.md). All 67 original files listed in its provenance manifest still matched their hashes in the untouched PC workspace. This retains the older eight-vertex graphics, matrix, topology and read-only SSD investigations as separate experiments.

New source includes the transfer profiler, two-project viewport review and mesh generator, development-runtime builder, sign-in verifier, launcher cleanup and tests. Six dispatcher/sign-in/cleanup tests passed; actual Blender runs verified the render transfer and pixel controls. Publication uses an explicit artifact allowlist and normalized paths. Personal scenes, machine identifiers, installed applications, model weights and caches remain local. [SHA256SUMS.json](SHA256SUMS.json) records published artifact hashes; the raw machine logs stay in the local evidence directory.
