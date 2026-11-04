bl_info = {
    "name": "AnharmonicLabs ThPU Raster",
    "author": "AnharmonicLabs",
    "version": (0, 1, 0),
    "blender": (5, 2, 0),
    "category": "Render",
    "location": "Render Properties > Render Engine",
    "description": "Opaque mesh rasterization through four emulated ThPU tiles",
}

from .thpu_engine import register, unregister
