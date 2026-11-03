# Profile the active ThPU camera renderer

From the directory containing `windows/`, `blender/` and `tools/`, supply the extracted release root. Windows uses the release's private, hash-verified Mesa staging helper. The command opens a separate background Blender process and leaves the source `.blend` untouched. The packaged 960×640 lab scene is the default.

```powershell
py -3 tools/profile_camera.py --runtime "$runtime" --out .\lab-camera-profile.json
```

To measure an animated project, add `--scene "D:\Scenes\level.blend" --frames 1 12 24 --repeats 3`. Pass `--blender "C:\path\to\blender.exe"` if needed. Each frame gets one warmup before its measured repetitions. Choose a new report filename for each run. Scene loading, animation frame selection, compositing, sequence editing, and writing an output PNG are outside the measurement. The profiler requires a single camera view. The report contains the raw color-buffer SHA-256, native tile counts, and measured wall time for each camera render.

| Time in milliseconds | What the clock includes |
|---|---|
| `scene_gather` | Evaluated mesh and material extraction, copies, per-face light calculation and array assembly inside `scene_arrays`, excluding projection calls |
| `vertex_project` | `gfx.thpu_raster_api.project`, including its Python bindings, native tile projection and host-side setup/assembly |
| `raster_api` | `gfx.thpu_raster_api.render`, including validation, host clipping/depth/texture sampling, tile arithmetic, buffer allocation and returned statistics |
| `engine_other` | The rest of the engine's camera callback, including camera setup, frame receipt and hash, RGBA conversion and transfer into Blender’s Combined pass |
| `blender_other` | The remainder of `bpy.ops.render.render(write_still=False)` outside the engine's camera callback |
| `total` | The full camera render call on this process, at the recorded image dimensions |

The five stage times add to `total` in each sample. Independent medians can differ from the median total. The measurements come from wrappers scoped to the disposable Blender process. They measure host wall time, including emulator execution. They do not separate individual instructions or measure interactive display latency.

The [Linux sample](linux-camera-profile.json) contains a warmup and three measured renders on Blender 5.2.3. All four raw frame hashes match `blender/demo/thpu-lab-demo.json` in the release. `engine_other` took the most time in this scene. On the OptiPlex, rerun the probe first. If this stage dominates there too, time the RGBA-to-float conversion and Combined pass assignment separately in `ThPURenderEngine.render`. For any proposed replacement, compare output hash, native per-tile counts and total camera wall time on the same scene and settings.
