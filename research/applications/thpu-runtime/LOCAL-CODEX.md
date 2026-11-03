# Run this build on the OptiPlex

Use a fresh extraction of the AnharmonicLabs ThPU graphics and language runtime. Preserve the currently open Blender session, the existing windows-build folder and both SSDs. The earlier OpenGL startup PASS is the baseline; this release has a new native scene raster library and new language operators.

1. Run `py -3 verify_files.py` from the extracted runtime to verify transfer integrity.
2. Run `py -3 thpu.py render --scene ".\blender\demo\thpu-lab-demo.blend" --out ".\optiplex-lab.png"` with an unused output name. Inspect the PNG and its JSON sidecar. Record the number of vertices, triangles, per-tile projection and shade operations, and the Blender version.
3. Open `Start-Blender.cmd` for a separate interactive session. In Rendered mode move the camera. The new ThPU engine supplies the scene pixels, and Mesa provides the Windows OpenGL context that displays them. To open the more detailed sample directly use `py -3 thpu.py viewport --scene ".\blender\demo\thpu-lab-demo.blend"`.
4. Run `py -3 thpu.py story --prompt "Once upon a time, a little dog" --tokens 48 --tile-attention --verify --json optiplex-story.json`. Report the output, score drift and separate dense/attention tile counts. This checkpoint and tokenizer are included.
5. For an available Command-R Q2_K checkpoint, run `python3 thpu.py chat35 --model "/path/to/c4ai-command-r-v01-Q2_K.gguf" --prompt "Your question" --max-tokens 16 --compare` from the extracted directory in Ubuntu WSL2. Use an existing copy if present. Downloading a new 13.82 GB checkpoint is optional. Record the model SHA, answer, layer coverage, score equality and separate timings. This model sends Q/K rotation in 40 layers to ThPU.

Return the paths to the new results with host/OS versions. Read the first relevant error and preserve the failed run if a local dependency or platform differs.
