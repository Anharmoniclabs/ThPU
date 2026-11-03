"""Exercise a stock Blender Workbench viewport, then verify presented color bytes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
MODES = ("native", "scalar", "tile")
GAINS = (28672, 20480, 26624)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def grade(rgb):
    """Independent Q1.15 multiply, rounded to nearest (all inputs positive)."""
    out = bytearray(len(rgb))
    for channel, gain in enumerate(GAINS):
        table = bytes((i * gain + 16384) >> 15 for i in range(256))
        out[channel::3] = rgb[channel::3].translate(table)
    return bytes(out)


def diff_pixels(a, b):
    if len(a) != len(b) or len(a) % 3:
        raise ValueError("Mismatched RGB frame sizes")
    return sum(a[i:i + 3] != b[i:i + 3] for i in range(0, len(a), 3))


def load_pose(folder, meta):
    blob = (folder / meta["file"]).read_bytes()
    header = f'P6\n{meta["width"]} {meta["height"]}\n255\n'.encode("ascii")
    if (not blob.startswith(header) or len(blob) != len(header) + meta["width"]*meta["height"]*3
            or hashlib.sha256(blob).hexdigest() != meta["sha256"]):
        raise ValueError(f"Invalid capture in {folder}")
    return blob[len(header):]


def verify(root):
    frames = {mode: read_json(root / mode / "frames.json") for mode in MODES}
    counters = {mode: read_json(root / mode / "present.json") for mode in ("scalar", "tile")}
    for mode, r in frames.items():
        if (r["status"] != "COMPLETE" or r["backend"] != "OPENGL" or len(r["frames"]) != 2
                or "llvmpipe" not in r["renderer"].lower() or r["changed_pixels_ge16"] <= 0):
            raise ValueError(f"Live Blender viewport missing for {mode}")
    for mode, r in counters.items():
        if r["mode"] != mode or r["errors"] or r["unsupported_uploads"] or r["uploads"] < 2:
            raise ValueError(f"Incomplete Mesa output-stage activity for {mode}: {r}")
    s, t = counters["scalar"], counters["tile"]
    if (s["qmuls"] != [0, 0, 0, 0] or len(t["qmuls"]) != 4 or min(t["qmuls"]) < 1
            or sum(t["qmuls"]) != 3*t["pixels"]):
        raise ValueError("Tile completion counts differ from the submitted RGB workload")
    results = []
    for i in range(2):
        native, scalar, tile = (load_pose(root / m, frames[m]["frames"][i]) for m in MODES)
        expected = grade(native)
        errors, changed = diff_pixels(expected, tile), diff_pixels(native, tile)
        if errors or scalar != tile or not changed:
            raise ValueError(f"Pose {i}: expected/scalar parity or changed-frame control failed.")
        results.append({"pose": i, "pixels": len(tile)//3, "different_from_ungraded": changed,
                        "different_from_scalar": 0, "different_from_independent_formula": errors,
                        "native_pose_sha256": frames["native"]["frames"][i]["sha256"],
                        "tile_pose_sha256": frames["tile"]["frames"][i]["sha256"]})
    summary = {"status": "PASS", "scope": "Mesa GLX final XImage color processing (Linux)",
               "blender": frames["tile"]["blender"], "renderer": frames["tile"]["renderer"],
               "gain_rgb_q15": list(GAINS), "poses": results, "tile_totals": t,
               "scalar_totals": s}
    return summary


def run(blender, library, output):
    if library is None or not library.is_file():
        raise FileNotFoundError("Build libthpu_present.so by running sh build.sh")
    if not os.getenv("DISPLAY") or not shutil.which("import"):
        raise RuntimeError("QA requires an X11 DISPLAY and ImageMagick's import program.")
    output.mkdir(exist_ok=True, parents=True)
    run_dir = Path(tempfile.mkdtemp(dir=output, prefix="present-")).resolve()
    print("Run evidence:", run_dir, flush=True)
    for mode in MODES:
        folder = run_dir / mode
        folder.mkdir()
        env = os.environ.copy()
        env.pop("LD_PRELOAD", None)
        env.update(THPU_VIEW_RUN=str(folder), THPU_PRESENT_MODE=mode,
                   THPU_PRESENT_REPORT=str(folder / "present.json"),
                   BLENDER_USER_RESOURCES=str(folder / "prefs"),
                   BLENDER_USER_CONFIG=str(folder / "prefs" / "config"),
                   LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe")
        if mode != "native":
            env["LD_PRELOAD"] = str(library.resolve())
        args = [str(blender), "--factory-startup", "--disable-autoexec", "--gpu-backend", "opengl",
                "-p", "50", "50", "800", "600", "--python-exit-code", "11", "--python",
                str(HERE / "fixture" / "frames.py")]
        print("Rendering two viewport poses:", mode, flush=True)
        with (folder / "blender.log").open("wb") as log:
            subprocess.run(args, env=env, stdout=log, stderr=log, timeout=180, check=True)
    summary = verify(run_dir)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blender", default="blender")
    ap.add_argument("--library", type=Path, default=HERE / "libthpu_present.so")
    ap.add_argument("--out", type=Path, default=Path("./thpu-present-results"))
    ap.add_argument("--verify", type=Path, help="Recheck an existing capture directory; no GUI")
    args = ap.parse_args()
    result = verify(args.verify) if args.verify else run(args.blender, args.library, args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
