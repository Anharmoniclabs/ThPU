"""Windows C ABI adapter for the existing restricted ThPU triangle rasterizer.

The four tile addresses select CPU software endpoints. Mapping quadrants to
tile IDs does not simulate NoC timing, transfer packets, or enable GPU silicon.
"""
import ctypes as C
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class Vertex(C.Structure):
    _fields_ = [(k, C.c_float) for k in ("x", "y", "r", "g", "b")]


class TileStats(C.Structure):
    _fields_ = [(k, C.c_uint64) for k in
                ("candidate_samples", "covered_samples", "edge_qmuls", "shade_qmuls", "mmio_completed")]


class Stats(C.Structure):
    _fields_ = [("tile", TileStats * 4)]


def scene():
    """Exact scene from research/applications/vulkan/client/draw.cpp."""
    dusk, violet = (.125, .125, .5), (.6875, .125, .75)
    blue, teal = (.125, .375, .875), (.0625, .8125, .75)
    pink, ice, gold = (.9375, .3125, .5625), (.875, .9375, .9375), (.9375, .75, .25)
    top, right, bot, left, mid = (0, -.875), (.3125, -.25), (0, .375), (-.3125, -.25), (0, -.1875)
    triangles = [
        [((-.9375, .8125), dusk), ((.0625, -.3125), blue), ((.6875, .8125), teal)],
        [((.9375, .8125), violet), ((.4375, -.125), pink), ((-.25, .8125), dusk)],
        [(top, ice), (right, pink), (mid, gold)],
        [(right, pink), (bot, teal), (mid, gold)],
        [(bot, teal), (left, blue), (mid, gold)],
        [(left, blue), (top, ice), (mid, gold)],
        [((-.75, -.625), ice), ((-.5625, -.625), gold), ((-.625, -.8125), pink)],
    ]
    return [(*point, *rgb) for tri in triangles for point, rgb in tri]


class Raster:
    def __init__(self):
        self.library = ROOT / "build/thpu_gfx.dll"
        self.lib = C.CDLL(str(self.library))
        self.lib.thpu_draw_rgba8.argtypes = [C.POINTER(C.c_uint8), C.c_uint32, C.c_uint32,
            C.POINTER(Vertex), C.c_uint32, C.POINTER(C.c_float), C.POINTER(C.c_uint8), C.POINTER(Stats)]
        self.lib.thpu_draw_rgba8.restype = C.c_int
        self.lib.thpu_raster_error.restype = C.c_char_p

    def draw(self, mapping=(0, 1, 2, 3), gain=(.75, .5, .875), width=64, height=64,
             vertices=None):
        if len(mapping) != 4 or sorted(mapping) != [0, 1, 2, 3]:
            raise ValueError("Tile map must be a permutation of 0,1,2,3")
        if not 1 <= width <= 1024 or not 1 <= height <= 1024:
            raise ValueError("Extent must be within 1..1024")
        if len(gain) != 3:
            raise ValueError("Three gains required")
        vertices = scene() if vertices is None else vertices
        buffer = (C.c_uint8 * (width * height * 4)).from_buffer_copy(bytes((8, 14, 25, 0)) * (width * height))
        packed = (Vertex * len(vertices))(*(Vertex(*v) for v in vertices))
        measured = Stats()
        rc = self.lib.thpu_draw_rgba8(buffer, width, height, packed, len(vertices),
                                    (C.c_float * 3)(*gain), (C.c_uint8 * 4)(*mapping), C.byref(measured))
        if rc:
            raise RuntimeError(self.lib.thpu_raster_error().decode("utf-8", "replace"))
        stats = [{k: getattr(t, k) for k, _ in TileStats._fields_} for t in measured.tile]
        return bytes(buffer), stats


def save_png(path, pixels, width, height):
    """Encode produced RGBA bytes without image-processing dependencies."""
    if len(pixels) != width * height * 4:
        raise ValueError("Pixel length does not match extent")
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    raw = b"".join(b"\0" + pixels[y*width*4:(y+1)*width*4] for y in range(height))
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" +
        chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)) +
        chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
