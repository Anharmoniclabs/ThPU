"""Run in background Blender after opening the generated ThPU-GFX.blend."""
import json
from pathlib import Path

import bpy
import numpy as np

root = Path(bpy.data.filepath).parent
report_path = root / "blender-report.json"
report = json.loads(report_path.read_text())
try:
    for label in ("normal", "alternate"):
        image = bpy.data.images.get("ThPU " + label)
        assert image is not None and image.packed_file is not None, label + " image missing or unpacked"
        assert tuple(image.size) == (64, 64)
        values = np.array(image.pixels[:], dtype=np.float32).reshape(64, 64, 4)
        pixels = np.rint(values[::-1] * 255).astype(np.uint8).tobytes()
        assert pixels == (root / (label + ".rgba")).read_bytes()
    assert bpy.context.scene.render.engine == "CYCLES"
    assert bpy.context.scene.cycles.device == "CPU"
    image_node = next(n for n in bpy.data.materials["ThPU pixels"].node_tree.nodes if n.type == "TEX_IMAGE")
    assert image_node.image.name == "ThPU normal"
    report["saved_scene_reopen"] = "PASS"
    print("THPU_PACKED_SCENE_REOPEN_PASS", flush=True)
except Exception:
    report.update(status="FAIL", saved_scene_reopen="FAIL")
    raise
finally:
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
