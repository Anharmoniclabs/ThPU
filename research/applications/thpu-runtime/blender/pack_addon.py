"""Package the legacy Blender add-on. Run this from the unpacked ThPU release."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip_path", type=Path)
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    gfx = here.parent / "gfx"
    entries = {
        "__init__.py": here / "__init__.py",
        "thpu_engine.py": here / "thpu_engine.py",
        "native/thpu_raster_api.py": gfx / "thpu_raster_api.py",
        "native/bin/thpu_scene.dll": gfx / "bin" / "thpu_scene.dll",
        "native/bin/libthpu_scene.so": gfx / "bin" / "libthpu_scene.so",
    }
    for f in entries.values():
        if not f.is_file():
            ap.error(f"Missing component: {f}")
    # Exclusive creation preserves existing packages. Delete the incomplete
    # new artifact if a write/read of a verified component fails mid-build.
    archive = ZipFile(args.zip_path, "x", ZIP_DEFLATED)
    try:
        with archive:
            for arcname, path in entries.items():
                archive.write(path, "anharmonic_thpu_raster/" + arcname)
    except BaseException:
        args.zip_path.unlink(missing_ok=True)
        raise
    print(args.zip_path.resolve())


if __name__ == "__main__":
    main()
