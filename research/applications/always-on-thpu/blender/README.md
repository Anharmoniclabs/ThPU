# Blender session routing

Launching Blender with `--python session.py` opts that process into the ThPU opaque-mesh renderer. Set `THPU_RUNTIME_ROOT` to the runtime directory containing `blender/thpu_engine.py` and `gfx/`. For a user project, place its absolute `.blend` path **after** the bootstrap on Blender's command line. This registers the engine before Blender reads the project. Use the managed launcher's private Mesa installation on the OptiPlex.

At launch and on each File → Open, a visible, editable scene with at least one mesh gets `THPU_RASTER`. Visible 3D view areas switch to Rendered shading. Selecting Rendered directs viewport mesh rasterization through ThPU. F12 uses the same engine with an orthographic or perspective scene camera. Blender and its normal display backend still composite the interface and present the resulting image. A file with no direct mesh object keeps its selected engine. To include a newly created scene or view, run `import thpu_session; thpu_session.route()` in the Python Console.

This mode renders opaque evaluated triangles, studio lighting and supported nearest/repeat UV textures. Complex materials may show their display color. Other object types, physical lighting, and full Cycles or EEVEE shader effects can change appearance or be absent. The scene eligibility check only looks for mesh data. An artist can choose another engine or shading mode at any time.

The bootstrap performs no file save or preference save. At ordinary project Save or Save As, handlers restore the previous engine and view mode for serialization and reapply the session overrides afterward. Other project edits save normally. In the Python Console run `import thpu_session; thpu_session.stop()` to remove session overrides and handlers. Launch Blender normally for a session with the user's usual settings.

## Read a frame receipt

To enable the optional JSON receipt, provide `THPU_ROUTING_STATUS` as an absolute path unique to the Blender job. In the Python Console, `thpu_session.status()` reads the equivalent live state. `file_generation` advances on each file load. `selected_engine` records selection, and `last_native_frame` stays null until the renderer produces output for that file. Its `kind` distinguishes viewport draws from final camera renders. Its `native.tiles` counters describe the last computed frame across the file's views, including tile operations completed and color writes. The timer samples state once a second. Use those samples for attribution, not frame history or display-refresh timing. `scene_object_types_at_selection` describes the original scene object types at selection and `surfaces.display_fallback_triangles` counts a subset of material approximations.

## Reproduce the file-load test

Use a fresh writable test directory. Set `THPU_RUNTIME_ROOT`, `THPU_ROUTING_STATUS` (a JSON path inside that directory) and `THPU_FILE_LOAD_QA` (the directory itself). With a working **GUI** display or the managed Mesa copy of Blender, use this command with absolute paths.

```text
blender --factory-startup --python-exit-code 3 --python <path-to-session.py> --python <path-to-qa/file_load.py>
```

Read `file-load.json` and require `result` to equal `PASS`. The test checks the persisted viewport receipt from the factory cube, opens the runtime's 20,304-triangle lab scene, then opens a temporary cube saved while routing was on. It verifies three distinct file generations with native draws, the unchanged demo SHA-256 and restoration of the saved cube's original engine and Solid view on opt-out. The Linux Blender 5.2.3 run is recorded in [file-load-linux.json](evidence/file-load-linux.json).
