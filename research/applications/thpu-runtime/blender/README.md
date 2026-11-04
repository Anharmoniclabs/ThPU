# ThPU Raster for Blender 5.2

Select **AnharmonicLabs ThPU** in Render Properties → Render Engine. Press **F12** to render the scene camera, or switch a 3D Viewport to **Rendered** shading and orbit. The scene color buffer comes from the four-address CPU-hosted ThPU rasterizer. Blender uses its normal graphics backend to display that buffer and draw its menus, controls, selection outlines and other overlays. Hiding overlays gives an unobstructed look at the raster output.

## Running it

The release launcher registers the engine for its Blender process. For persistent access in a personal Blender profile, use Preferences → Add-ons → Install from Disk, choose `AnharmonicLabs_ThPU_Blender_Addon.zip`, then enable the add-on. That inner ZIP includes both x64 native libraries. A Windows system that needs Mesa to open Blender still needs the working Mesa application-local launch path. The add-on registers only after Blender can start.

Developers using the extracted source can add this directory to Blender Python's module search path, import `thpu_engine`, call `thpu_engine.register()`, then set `bpy.context.scene.render.engine = "THPU_RASTER"`. The source-tree loader resolves the native raster package in `../gfx`. To rebuild the standalone add-on ZIP after changing the engine or either library, run `python pack_addon.py NEW_ZIP_PATH`.

Open `demo/thpu-lab-demo.blend` with the engine registered to view the included lab scene. `demo/scene.py` builds the scene procedurally, and the adjacent PNG is the actual camera render through this engine. The recorded Linux render produced a 960×640 image from 11,044 vertices and 20,304 input triangles. The adjacent JSON records elapsed time including image output on that host.

## Supported graphics path

Blender supplies evaluated mesh vertices, triangulated faces, object instances, materials and projection matrices. Per instance, the ThPU matrix routine projects the object's vertices to homogeneous clip coordinates. For trivial zero and power-of-two products the original fabric implementation uses exact host shortcuts. Other supported products execute tile QMUL instructions.

The native backend clips triangles and splits the image into four quadrants. Initial edge products for coverage and the material RGB × light products at passing fragments execute through the four addressed tiles. Host loops advance edge values, interpolate depth, run depth tests and store the returned colors. Blender's final render consumes that buffer as the Combined pass. In interactive Rendered shading the presenter uploads the completed buffer and draws it as a rectangle. Ordinary Solid shading uses Blender Workbench.

Supported scenes use opaque evaluated mesh instances, constant material colors or UV image textures, flat two-sided studio light, perspective or orthographic projection and a depth buffer. A constant Principled BSDF Base Color is read when it is the active Surface shader. To texture a mesh, connect an Image Texture's Color output directly to that Base Color. Use Flat projection, Repeat extension and a mesh with an active render UV map. Leave Vector unconnected, link Texture Coordinate → UV, or specify the active map using a UV Map node. The sampler uses nearest filtering for all image nodes; image alpha is ignored. Static file and generated images up to 4096×4096 can be read in sRGB, Linear Rec.709 or Non-Color space. The renderer uses the per-loop UVs to preserve seams and samples perspective-correct coordinates at visible pixels. Unsupported surface graphs use the material's viewport display color; the frame record counts those triangles. Procedural shader graphs, transparency, scene lights, shadows, volumes, curves without a mesh conversion, hair, panoramic cameras and path tracing are outside this engine's first implementation. F12 supports up to 4096 pixels in either axis. The interactive viewport defaults to a 640-pixel longest-edge cap, configurable in Render Properties → ThPU Raster.

## Evidence and reproduction

The QA tests start their own scene. The regular launcher doesn't run these automatically.

- `qa/final_render.py` renders a two-material scene, decodes both saved PNGs and changes only one tile's light input as a causal control. From the release root, invoke `blender -b --factory-startup --python-exit-code 11 --python blender/qa/final_render.py -- NEW_OUTPUT_DIR`. See `evidence/final.json`, `final-baseline.png` and `final-perturb.png`.
- `qa/smoke.py` drives a real Blender GUI, translates and rotates a mesh, perturbs one tile, and restores it. It captures the presented viewport pixels in all four states. Point `THPU_SMOKE_OUT` at a fresh writable directory, then run `blender --factory-startup --disable-autoexec --gpu-backend opengl -p 50 50 800 600 --python-exit-code 11 --python blender/qa/smoke.py`. Keep its new window unobscured. Check `viewport.json` for `status: PASS` (the Blender exit code alone does not establish success).
- `qa/texture_smoke.py` creates one UV-mapped object and changes only its linked checker image. Run it as a dedicated GUI script or with `-b` in a fresh Blender process with `THPU_SMOKE_OUT` set. Inspect `evidence/texture` for both sets of images and reports. Both tests require visible changes when the image is swapped and exact restoration of the first pose.
- The `projection` and `native` fields identify real tile work separately. Set `THPU_FRAME_HASH=1` to add a raw top-down RGBA8 digest in `thpu_engine.LAST_FRAME`. After installing the ZIP, the equivalent import is `from anharmonic_thpu_raster import thpu_engine`.
