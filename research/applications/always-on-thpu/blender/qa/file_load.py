"""GUI regression: startup cube, File > Open demo, reopen a saved cube, opt out."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import bpy
import thpu_session

out = Path(os.environ["THPU_FILE_LOAD_QA"])
out.mkdir(parents=True, exist_ok=True)
demo = Path(os.environ["THPU_RUNTIME_ROOT"]) / "blender" / "demo" / "thpu-lab-demo.blend"
saved_cube = out / "session-cube.blend"
original = hashlib.sha256(demo.read_bytes()).hexdigest()
report = {"blender": bpy.app.version_string, "platform": sys.platform, "frames": []}
started = time.monotonic()


def tick():
    try:
        if time.monotonic() - started > 120:
            raise TimeoutError(f"Waiting for native draw: {thpu_session.status()}")
        status = thpu_session.status()
        receipt = json.loads(Path(os.environ["THPU_ROUTING_STATUS"]).read_text(encoding="utf-8"))
        frame = receipt["last_native_frame"]
        if (receipt["file_generation"] != status["file_generation"]
                or receipt["file"] != status["file"] or not frame or frame["kind"] != "viewport"):
            return 0.5
        assert status["selected_engine"] == "THPU_RASTER"
        tiles = frame["native"]["tiles"]
        assert frame["native"]["mode"] == "four_tile_isa"
        assert len(tiles) == 4 and all(t["completed"] > 0 for t in tiles)
        assert sum(t["color_writes"] for t in tiles) > 0
        stage = len(report["frames"])
        assert status["file_generation"] == stage + 1
        report["frames"].append({
            "file": status["file"] or "(factory cube)",
            "generation": status["file_generation"], "kind": frame["kind"],
            "triangles": frame["triangles"], "projection_qmuls": frame["projection"]["tile_qmuls"],
            "raster_completed": [t["completed"] for t in tiles],
            "color_writes": [t["color_writes"] for t in tiles],
        })
        if stage == 0:
            assert frame["triangles"] == 12
            bpy.ops.wm.save_as_mainfile(filepath=str(saved_cube))
            assert bpy.context.scene.render.engine == "THPU_RASTER"
            bpy.ops.wm.open_mainfile(filepath=str(demo))
        elif stage == 1:
            assert frame["triangles"] > 20_000 and status["file"] == demo.name
            bpy.ops.wm.open_mainfile(filepath=str(saved_cube))
        else:
            assert frame["triangles"] == 12 and status["file"] == saved_cube.name
            thpu_session.stop()
            report["restored_engine"] = bpy.context.scene.render.engine
            report["restored_views"] = [a.spaces.active.shading.type for w in
                bpy.context.window_manager.windows for a in w.screen.areas if a.type == "VIEW_3D"]
            assert report["restored_engine"] == "CYCLES" or report["restored_engine"].startswith("BLENDER")
            assert report["restored_views"] and all(x == "SOLID" for x in report["restored_views"])
            report["demo_sha256"] = original
            assert original == hashlib.sha256(demo.read_bytes()).hexdigest()
            report["result"] = "PASS"
    except Exception:
        report.update(result="ERROR", error=traceback.format_exc())
    if "result" in report:
        (out / "file-load.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(report["result"], report.get("error", ""), flush=True)
        bpy.ops.wm.quit_blender()
        return None
    return 0.5


bpy.context.preferences.view.show_splash = False
bpy.app.timers.register(tick, first_interval=1, persistent=True)
