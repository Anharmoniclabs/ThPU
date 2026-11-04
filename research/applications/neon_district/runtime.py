#!/usr/bin/env python3
"""Playable procedural city whose clip coordinates are produced by ThPU tiles."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw


HERE = Path(__file__).resolve().parent
OPENARENA = HERE.parent / "openarena"


def validate_manifest(data):
    required = {"schema_version", "id", "title", "seed", "world_extent",
                "building_count", "road_width", "palette"}
    if set(data) != required or data["schema_version"] != 1:
        raise ValueError("game package does not match schema version 1")
    if not isinstance(data["id"], str) or not data["id"] or len(data["id"]) > 96:
        raise ValueError("invalid game id")
    if not isinstance(data["title"], str) or not data["title"] or len(data["title"]) > 96:
        raise ValueError("invalid game title")
    if not isinstance(data["seed"], int) or not 0 <= data["seed"] <= 0xffffffff:
        raise ValueError("invalid seed")
    if not 16 <= float(data["world_extent"]) <= 160:
        raise ValueError("world_extent is out of bounds")
    if not isinstance(data["building_count"], int) or not 12 <= data["building_count"] <= 512:
        raise ValueError("building_count is out of bounds")
    if not 2 <= float(data["road_width"]) <= 12:
        raise ValueError("road_width is out of bounds")
    palette = data["palette"]
    if set(palette) != {"sky", "ground", "cyan", "magenta", "amber"}:
        raise ValueError("invalid palette keys")
    for value in palette.values():
        if not isinstance(value, str) or len(value) != 6 or any(c not in "0123456789abcdefABCDEF" for c in value):
            raise ValueError("palette colors must be six hexadecimal digits")
    return data


def load_manifest(path):
    return validate_manifest(json.loads(Path(path).read_text()))


def build_library(build_dir):
    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    output = build_dir / "libthpu_neon.so"
    sources = [OPENARENA / "emulator" / "isa.cpp", OPENARENA / "math" / "matrix.cpp"]
    headers = [OPENARENA / "include" / "fabric.h", OPENARENA / "math" / "matrix.h"]
    missing = [str(p) for p in [*sources, *headers] if not p.is_file()]
    if missing:
        raise RuntimeError("missing OpenArena ThPU backend files: " + ", ".join(missing))
    newest = max(p.stat().st_mtime_ns for p in [*sources, *headers])
    if not output.exists() or output.stat().st_mtime_ns < newest:
        subprocess.run([
            "g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-ffp-contract=off",
            "-I" + str(OPENARENA / "include"), "-I" + str(OPENARENA / "math"),
            *(str(p) for p in sources), "-o", str(output)
        ], check=True)
    return output


class TileTransform:
    def __init__(self, library):
        self.lib = ctypes.CDLL(str(Path(library).resolve()))
        self.lib.otc_matrix_create.restype = ctypes.c_void_p
        self.lib.otc_matrix_destroy.argtypes = [ctypes.c_void_p]
        self.lib.otc_matrix_transform.argtypes = [ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t, ctypes.POINTER(ctypes.c_float)]
        self.lib.otc_matrix_transform.restype = ctypes.c_int
        self.lib.otc_matrix_qmuls.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        self.lib.otc_matrix_qmuls.restype = ctypes.c_uint64
        self.lib.otc_matrix_products.argtypes = [ctypes.c_void_p]
        self.lib.otc_matrix_products.restype = ctypes.c_uint64
        self.handle = self.lib.otc_matrix_create()
        if not self.handle:
            raise RuntimeError("could not create four-tile ThPU fabric")

    def close(self):
        if self.handle:
            self.lib.otc_matrix_destroy(self.handle)
            self.handle = None

    def __del__(self):
        self.close()

    def transform(self, matrix, vertices):
        matrix = np.ascontiguousarray(np.asarray(matrix, dtype=np.float32).T.reshape(-1))
        vertices = np.ascontiguousarray(vertices, dtype=np.float32).reshape(-1, 4)
        output = np.empty_like(vertices)
        rc = self.lib.otc_matrix_transform(
            self.handle,
            matrix.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vertices.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(vertices), output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if rc:
            raise RuntimeError(f"ThPU transform failed with status {rc}")
        return output

    def counters(self):
        return {
            "qmuls_by_tile": [int(self.lib.otc_matrix_qmuls(self.handle, i)) for i in range(4)],
            "nontrivial_products": int(self.lib.otc_matrix_products(self.handle))
        }


@dataclass
class Camera:
    x: float = 0.0
    y: float = 2.1
    z: float = 9.5
    yaw: float = 0.0


def _hex(value):
    return tuple(bytes.fromhex(value))


def _perspective(fov, aspect, near, far):
    f = np.float32(1.0 / math.tan(fov / 2))
    m = np.zeros((4, 4), np.float32)
    m[0, 0] = f / np.float32(aspect)
    m[1, 1] = f
    m[2, 2] = np.float32((far + near) / (near - far))
    m[2, 3] = np.float32((2 * far * near) / (near - far))
    m[3, 2] = -1
    return m


def _view(camera):
    c, s = np.float32(math.cos(camera.yaw)), np.float32(math.sin(camera.yaw))
    rotation = np.array([[c, 0, -s, 0], [0, 1, 0, 0], [s, 0, c, 0], [0, 0, 0, 1]], np.float32)
    translation = np.eye(4, dtype=np.float32)
    translation[:3, 3] = (-camera.x, -camera.y, -camera.z)
    return rotation @ translation


def _box(x, z, w, d, h):
    y0 = 0.0
    return np.array([
        [x-w, y0, z-d, 1], [x+w, y0, z-d, 1], [x+w, h, z-d, 1], [x-w, h, z-d, 1],
        [x-w, y0, z+d, 1], [x+w, y0, z+d, 1], [x+w, h, z+d, 1], [x-w, h, z+d, 1]
    ], np.float32)


FACES = ((0,1,2,3), (5,4,7,6), (4,0,3,7), (1,5,6,2), (3,2,6,7))


class Game:
    def __init__(self, manifest, library, width=640, height=360):
        self.manifest = validate_manifest(dict(manifest))
        self.width, self.height = int(width), int(height)
        self.camera = Camera()
        self.tile = TileTransform(library)
        self.mode = "tile"
        self.scanner = 0.0
        self.frame_number = 0
        self.last_frame_ms = 0.0
        self._frame_times = []
        rng = np.random.default_rng(self.manifest["seed"])
        extent = float(self.manifest["world_extent"])
        road = float(self.manifest["road_width"])
        buildings = []
        attempts = 0
        while len(buildings) < self.manifest["building_count"] and attempts < 10000:
            attempts += 1
            x, z = rng.uniform(-extent, extent, 2)
            if abs(x) < road or abs(z) < road or x*x + (z-8)**2 < 30:
                continue
            w, d = rng.uniform(0.8, 2.2, 2)
            h = rng.uniform(2.5, 16.0)
            color = int(rng.integers(0, 3))
            buildings.append((x, z, w, d, h, color))
        self.buildings = buildings
        self.vertices = np.concatenate([_box(*b[:5]) for b in buildings])

    def apply_input(self, keys, dt=1/30):
        keys = set(keys)
        speed = 7.0 * dt
        if "shift" in keys:
            speed *= 2.0
        if "q" in keys or "left" in keys:
            self.camera.yaw -= 1.45 * dt
        if "e" in keys or "right" in keys:
            self.camera.yaw += 1.45 * dt
        forward = (math.sin(self.camera.yaw), -math.cos(self.camera.yaw))
        side = (math.cos(self.camera.yaw), math.sin(self.camera.yaw))
        direction = (1 if "w" in keys or "up" in keys else 0) - (1 if "s" in keys or "down" in keys else 0)
        strafe = (1 if "d" in keys else 0) - (1 if "a" in keys else 0)
        self.camera.x += speed * (direction * forward[0] + strafe * side[0])
        self.camera.z += speed * (direction * forward[1] + strafe * side[1])
        if "space" in keys:
            self.scanner = 1.0
        self.scanner = max(0.0, self.scanner - dt * 0.65)

    @staticmethod
    def cpu_transform(matrix, vertices):
        # Explicit binary32 column-order accumulation matches matrix.cpp.
        out = np.empty_like(vertices, dtype=np.float32)
        m = np.asarray(matrix, dtype=np.float32)
        v = np.asarray(vertices, dtype=np.float32)
        for row in range(4):
            value = np.float32(m[row, 0] * v[:, 0])
            value = np.float32(value + np.float32(m[row, 1] * v[:, 1]))
            value = np.float32(value + np.float32(m[row, 2] * v[:, 2]))
            value = np.float32(value + np.float32(m[row, 3] * v[:, 3]))
            out[:, row] = value
        return out

    def _transform(self, matrix, perturb=False):
        if self.mode == "tile":
            clip = self.tile.transform(matrix, self.vertices)
            if perturb:
                clip[:, 0] += np.float32(0.075) * clip[:, 3]
            return clip
        return self.cpu_transform(matrix, self.vertices)

    def render(self, perturb=False, telemetry_overlay=True):
        start = time.perf_counter()
        palette = self.manifest["palette"]
        sky = _hex(palette["sky"])
        ground = _hex(palette["ground"])
        image = Image.new("RGB", (self.width, self.height), sky)
        draw = ImageDraw.Draw(image, "RGB")
        horizon = int(self.height * 0.56)
        draw.rectangle((0, horizon, self.width, self.height), fill=ground)
        # Perspective road guides make motion and turn response obvious.
        for i in range(-7, 8):
            x0 = self.width//2 + i*8
            x1 = self.width//2 + i*72
            draw.line((x0, horizon, x1, self.height), fill=(14, 29, 47), width=1)
        for y in range(horizon+10, self.height, 24):
            draw.line((0, y, self.width, y), fill=(10, 22, 36), width=1)

        matrix = _perspective(math.radians(70), self.width/self.height, 0.1, 160.0) @ _view(self.camera)
        clip = self._transform(matrix, perturb)
        w = clip[:, 3]
        valid = w > 0.08
        ndc = np.zeros((len(clip), 3), np.float32)
        ndc[valid] = clip[valid, :3] / w[valid, None]
        screen = np.empty((len(clip), 2), np.float32)
        screen[:, 0] = (ndc[:, 0] * .5 + .5) * self.width
        screen[:, 1] = (1 - (ndc[:, 1] * .5 + .5)) * self.height
        colors = [_hex(palette["cyan"]), _hex(palette["magenta"]), _hex(palette["amber"])]
        faces = []
        for index, building in enumerate(self.buildings):
            base = index * 8
            for face_index, face in enumerate(FACES):
                ids = [base + i for i in face]
                if not all(valid[ids]):
                    continue
                points = [tuple(screen[i]) for i in ids]
                if max(p[0] for p in points) < 0 or min(p[0] for p in points) >= self.width:
                    continue
                if max(p[1] for p in points) < 0 or min(p[1] for p in points) >= self.height:
                    continue
                depth = float(np.mean(ndc[ids, 2]))
                base_color = colors[building[5]]
                shade = (0.11, 0.15, 0.19, 0.22, 0.28)[face_index]
                fill = tuple(max(3, int(c * shade)) for c in base_color)
                faces.append((depth, points, fill, base_color, face_index, building[4]))
        faces.sort(reverse=True, key=lambda item: item[0])
        for _, points, fill, neon, face_index, height in faces:
            draw.polygon(points, fill=fill)
            if face_index == 4:
                draw.line(points + [points[0]], fill=tuple(min(255, int(c*.72)) for c in neon), width=1)
            elif height > 9 and face_index in (0, 1):
                ys = [p[1] for p in points]
                y = int(min(ys) + (max(ys)-min(ys))*.34)
                x0, x1 = int(min(p[0] for p in points)), int(max(p[0] for p in points))
                draw.line((x0, y, x1, y), fill=neon, width=1)
        # HUD and scanner are presentation work on the CPU host.
        cyan = _hex(palette["cyan"])
        magenta = _hex(palette["magenta"])
        draw.line((self.width//2-9, self.height//2, self.width//2+9, self.height//2), fill=cyan)
        draw.line((self.width//2, self.height//2-9, self.width//2, self.height//2+9), fill=cyan)
        if self.scanner:
            radius = int((1-self.scanner)*self.width*.55 + 24)
            draw.ellipse((self.width//2-radius, self.height//2-radius,
                          self.width//2+radius, self.height//2+radius), outline=magenta, width=2)
        if telemetry_overlay:
            draw.rectangle((14, 13, 242, 61), fill=(3, 7, 18), outline=cyan)
            draw.text((24, 21), self.manifest["title"], fill=cyan)
            draw.text((24, 40), f"BACKEND {self.mode.upper()}  FRAME {self.frame_number:06d}", fill=(174, 193, 216))
        self.frame_number += 1
        self.last_frame_ms = (time.perf_counter() - start) * 1000
        self._frame_times.append(self.last_frame_ms)
        self._frame_times = self._frame_times[-600:]
        return image

    def telemetry(self):
        times = np.array(self._frame_times or [0], np.float64)
        result = {
            "title": self.manifest["title"], "mode": self.mode,
            "frame": self.frame_number, "frame_ms": self.last_frame_ms,
            "median_ms": float(np.percentile(times, 50)),
            "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99)),
            "camera": {"x": self.camera.x, "y": self.camera.y, "z": self.camera.z, "yaw": self.camera.yaw},
            "vertices": len(self.vertices), "buildings": len(self.buildings)
        }
        result.update(self.tile.counters())
        return result

    def png(self, perturb=False):
        buffer = io.BytesIO()
        self.render(perturb).save(buffer, "PNG", optimize=False)
        return buffer.getvalue()

