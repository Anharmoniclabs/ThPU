"""Session-only routing of Blender opaque-mesh views and camera renders."""
from collections import Counter
import importlib
import json
import os
from pathlib import Path
import sys

import bpy
from bpy.app.handlers import persistent

ENGINE = "THPU_RASTER"
_engine = None
_active = False
_generation = 0
_previous_scenes = {}
_previous_spaces = {}
_selection_info = {}
_status_path = None
_last_status = None
_saving = False


def _renderer():
    for cls in bpy.types.RenderEngine.__subclasses__():
        if getattr(cls, "is_registered", False) and getattr(cls, "bl_idname", None) == ENGINE:
            return sys.modules[cls.__module__]
    root = Path(os.environ["THPU_RUNTIME_ROOT"]).resolve()
    expected = root / "blender" / "thpu_engine.py"
    if not expected.is_file():
        raise RuntimeError(f"Missing runtime renderer: {expected}")
    sys.path.insert(0, str(expected.parent))
    module = importlib.import_module("thpu_engine")
    module.register()
    return module


def _windows():
    return tuple(bpy.context.window_manager.windows)


def _route(scene):
    key = scene.as_pointer()
    if key not in _previous_scenes:
        counts = Counter(obj.type for obj in scene.objects)
        _selection_info[key] = dict(sorted(counts.items()))
        if not counts["MESH"] or not scene.is_editable:
            return
        _previous_scenes[key] = scene.render.engine
        scene.render.engine = ENGINE


def route():
    """Select the mesh engine and rendered views for the current file."""
    if not _active:
        return
    scenes = [window.scene for window in _windows()] or [bpy.context.scene]
    for scene in scenes:
        if scene:
            _route(scene)
    if not bpy.app.background:
        for window in _windows():
            if window.scene.render.engine != ENGINE:
                continue
            for area in window.screen.areas:
                if area.type != "VIEW_3D":
                    continue
                space = area.spaces.active
                key = space.as_pointer()
                if key not in _previous_spaces:
                    _previous_spaces[key] = space.shading.type
                    space.shading.type = "RENDERED"
                    area.tag_redraw()


def _restore():
    for scene in bpy.data.scenes:
        previous = _previous_scenes.get(scene.as_pointer())
        if previous and scene.render.engine == ENGINE:
            scene.render.engine = previous
    for screen in bpy.data.screens:
        for area in screen.areas:
            space = area.spaces.active
            previous = _previous_spaces.get(space.as_pointer())
            if previous and area.type == "VIEW_3D" and space.shading.type == "RENDERED":
                space.shading.type = previous
                area.tag_redraw()


def status():
    """Counts are from the last native frame in this file, across all its views."""
    scene = bpy.context.scene
    frame = _engine.LAST_FRAME if _engine and _active else {}
    return {
        "pid": os.getpid(), "file": Path(bpy.data.filepath).name,
        "file_generation": _generation, "routing_enabled": _active,
        "selected_engine": scene.render.engine if scene else None,
        "scope": "opaque_mesh_preview_and_camera",
        "scene_object_types_at_selection": _selection_info.get(scene.as_pointer(), {}) if scene else {},
        "last_native_frame": dict(frame) if frame else None,
    }


def _publish():
    global _last_status
    if _status_path:
        data = json.dumps(status(), indent=2)
        if data != _last_status:
            temporary = _status_path.with_name(_status_path.name + f".{os.getpid()}.tmp")
            try:
                temporary.write_text(data + "\n", encoding="utf-8")
                os.replace(temporary, _status_path)
            except OSError as exc:
                print(f"ThPU status write failed: {exc}", flush=True)
                return
            _last_status = data


def _tick():
    if not _active:
        return None
    if not _saving:
        _publish()
    return 1.0


@persistent
def _loaded(*_):
    global _generation, _saving
    _saving = False
    _generation += 1
    _previous_spaces.clear()
    _previous_scenes.clear()
    _selection_info.clear()
    _engine.LAST_FRAME.clear()
    route()
    _publish()


# Save the underlying project's engine and shading. Reapply only overrides
# that were still active at save time; preserve manual engine/shading choices.
@persistent
def _before_save(*_):
    global _saving
    _saving = True
    by_key = {s.as_pointer(): s for s in bpy.data.scenes}
    for key in list(_previous_scenes):
        if key not in by_key or by_key[key].render.engine != ENGINE:
            del _previous_scenes[key]
    spaces = {a.spaces.active.as_pointer(): a.spaces.active
              for s in bpy.data.screens for a in s.areas if a.type == "VIEW_3D"}
    for key in list(_previous_spaces):
        if key not in spaces or spaces[key].shading.type != "RENDERED":
            del _previous_spaces[key]
    _restore()


@persistent
def _after_save(*_):
    global _saving
    if not _saving:
        return
    for scene in bpy.data.scenes:
        if scene.as_pointer() in _previous_scenes:
            scene.render.engine = ENGINE
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D" and area.spaces.active.as_pointer() in _previous_spaces:
                area.spaces.active.shading.type = "RENDERED"
                area.tag_redraw()
    _saving = False


def _hooks():
    hooks = bpy.app.handlers
    return ((hooks.load_post, _loaded), (hooks.save_pre, _before_save),
            (hooks.save_post, _after_save), (hooks.save_post_fail, _after_save))


def start():
    global _active, _engine, _status_path
    if _active:
        return
    _engine = _renderer()
    if os.environ.get("THPU_ROUTING_STATUS"):
        _status_path = Path(os.environ["THPU_ROUTING_STATUS"]).resolve()
        _status_path.parent.mkdir(parents=True, exist_ok=True)
    for collection, callback in _hooks():
        collection.append(callback)
    _active = True
    _loaded()
    bpy.app.timers.register(_tick, first_interval=0.25, persistent=True)


def stop():
    global _active
    if not _active:
        return
    _active = False
    for collection, callback in _hooks():
        collection.remove(callback)
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    _restore()
    _previous_scenes.clear()
    _previous_spaces.clear()
    _publish()
