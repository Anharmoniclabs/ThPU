# OptiPlex research record

These observations come from the owner's Windows reports and console transcripts. The repositories and checksums below identify related reproducible code. The original machine-specific logs and scenes remain with the owner. Linux replay evidence and Windows results are labeled separately.

| Windows experiment | Observation supplied by the owner | What the result establishes |
| --- | --- | --- |
| Stock Blender startup | Blender initially reported a requirement for OpenGL 4.3 or higher. The offline launcher subsequently opened Blender 5.2.3 using llvmpipe and OpenGL 4.6. The repeat probe observed PASS 13.8 s after launch at a 0.75 s polling interval. | The privately staged Mesa software provider allowed the real viewport to open on the OptiPlex. The 13.8 s is time until the probe observed a pass. |
| Four-tile geometry | Eight vertices, 12 QMULs per tile, maximum coordinate error 0.0. A separate numerical check reproduced 2,436 outputs across 609 vertices. | Blender consumed coordinates returned by the CPU-emulated ThPU. Mesa drew the viewport in this baseline. |
| Windows graphics mapping | 8,840 route checks passed and 48 mapping checks matched archived RTL pixels. A saved scene reopened. Median raster call was 0.5692 ms without an equivalent native raster timing in that report. | Per-case routing and raster parity. The median covers one raster call and cannot establish a whole-application speedup. |
| Storage-controller investigation | The inventory identified an Axiom C560/P0614D data SSD and a Toshiba THNSN5256GPUK/5KDA4103 Windows boot SSD. The Axiom part number and hardware revision remained unknown. | The investigated release notes and compatibility workbook gave no verified way to load a custom program into that board's controller RAM, execute it and read the result. The owner reported no drive modification. Controller execution is separate from CPU-based tile emulation. |

The mirrored Silicon Motion P0614D release notes (page 2) associate firmware and manufacturing-tool versions. Page 5 distinguishes controller variants. The compatibility workbook's first sheet, cells A1:E5, lists firmware compatibility. These are the local investigator's document observations. Matching a firmware string did not identify the Axiom board. The startup, rendering and language paths run independently of that investigation.

The historical sparse Windows checkout was pinned at `f21135922a7c0e3bd935ef95088b727478083e31`. Its source transfer omitted 67 binary evidence files. Sparse checkout coverage describes that specific local copy. Use binary-safe Git transfer for the newer offline kit.

See the [Windows probes and Linux controls](../applications/windows-validation/README.md), [measured topology costs and benefits](../applications/thpu-runtime/topology/ADVANTAGES.md), [source and evidence for the separate full-scene custom renderer](../applications/thpu-runtime/blender/README.md) and [managed Windows deployment](../applications/always-on-thpu/LOCAL-CODEX.md).
