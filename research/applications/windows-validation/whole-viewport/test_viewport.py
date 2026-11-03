"""Test the OpenGL rendering path of the shipped ThPU Windows Blender build."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from pecheck import inspect_driver

HERE = Path(__file__).resolve().parent
MESA_SHA = "e833d30337077e5890bf6a7147b7f2d27526b6f4647b32d8c8151fc57860c7f2"
TILE_SHA = "b04eeff9ebda7191a1775b9f148d83e02ed94ef41b1a9dbe311a96dd6839dd03"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_report(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def stage_blender(exe, into):
    if not exe.is_file() or not (exe.parent / "5.2" / "scripts").is_dir():
        raise ValueError(f"Select the blender.exe from a complete Blender 5.2 install: {exe}")
    if into.resolve().is_relative_to(exe.resolve().parent):
        raise ValueError("Private staging must be outside the Blender installation.")
    args = [str(Path(os.environ["SystemRoot"]) / "System32" / "robocopy.exe"),
            str(exe.parent), str(into), "/E", "/XJ", "/R:1", "/W:1",
            "/NFL", "/NDL", "/NJH", "/NJS", "/NP", "/XF", "opengl32.dll"]
    code = subprocess.run(args, check=False).returncode
    if code >= 8:
        raise RuntimeError(f"Could not copy the Blender install (robocopy {code}).")
    staged = into / exe.name
    if digest(staged) != digest(exe):
        raise RuntimeError("Staged Blender executable differs from its source.")
    return staged


def run_frames(exe, driver, folder, control):
    folder.mkdir()
    appgl = exe.parent / "opengl32.dll"
    shutil.copyfile(driver, appgl)
    wanted = digest(driver)
    if digest(appgl) != wanted:
        raise RuntimeError("Staged GL driver hash mismatch.")
    env = os.environ.copy()
    for key in ("GALLIUM_DRIVER", "LIBGL_ALWAYS_SOFTWARE", "MESA_GL_VERSION_OVERRIDE",
                "MESA_GLSL_VERSION_OVERRIDE", "MESA_LOADER_DRIVER_OVERRIDE"):
        env.pop(key, None)
    if control:
        env.update(GALLIUM_DRIVER="llvmpipe", LIBGL_ALWAYS_SOFTWARE="1")
    profile = folder / "profile"
    profile.mkdir()
    env.update(THPU_VIEW_RUN=str(folder), BLENDER_USER_RESOURCES=str(profile),
               BLENDER_USER_CONFIG=str(profile / "config"), TEMP=str(profile), TMP=str(profile))
    args = [str(exe), "--factory-startup", "--disable-autoexec", "--gpu-backend", "opengl",
            "-p", "50", "50", "800", "600", "--python-exit-code", "11", "--python", str(HERE / "frames.py")]
    with (folder / "blender.log").open("wb") as log:
        proc = subprocess.run(args, env=env, cwd=exe.parent, stdout=log, stderr=log,
                              timeout=200, check=False)
    if proc.returncode or not (folder / "frames.json").is_file():
        raise RuntimeError(f"No completed Blender run (exit {proc.returncode}). See {folder / 'blender.log'}")
    r = json.loads((folder / "frames.json").read_text(encoding="utf-8"))
    if r["status"] != "COMPLETE":
        raise RuntimeError(f"Viewport error: {r.get('error', r['status'])}")
    version = re.search(r"(\d+)\.(\d+)", r["version"])
    if (r["backend"].upper() != "OPENGL" or not version or
            tuple(map(int, version.groups())) < (4, 3) or len(r["frames"]) != 2):
        raise RuntimeError("The process did not complete two OpenGL 4.3+ viewport draws.")
    provider = r.get("provider", {})
    if (not provider.get("context_current") or
            provider.get("wgl_sha256") != wanted or
            Path(provider.get("wgl_path") or ".").resolve() != appgl.resolve()):
        raise RuntimeError("Wrong or unverifiable active OpenGL module; see frames.json.")
    if provider.get("gl_renderer") != r["renderer"] or provider.get("gl_vendor") != r["vendor"]:
        raise RuntimeError("The current WGL context and Blender disagree on the renderer identity.")
    if control and "llvmpipe" not in r["renderer"].lower():
        raise RuntimeError("The reference used a renderer other than llvmpipe.")
    return r


def pixels(folder, frame, index):
    path = folder / f"view-{index}.ppm"
    payload = path.read_bytes()
    w, h = frame["width"], frame["height"]
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    if (frame["file"] != path.name or not payload.startswith(header) or
            len(payload) != len(header) + 3*w*h or
            hashlib.sha256(payload).hexdigest() != frame["sha256"]):
        raise ValueError(f"Invalid frame evidence: {path}")
    return payload[len(header):]


def compare(ref, candidate, folder):
    comparisons = []
    for i, (a, b) in enumerate(zip(ref["frames"], candidate["frames"])):
        if (a["width"], a["height"]) != (b["width"], b["height"]):
            raise ValueError("Reference and candidate frame sizes differ.")
        left = pixels(folder / "A-Mesa", a, i)
        right = pixels(folder / "B-candidate", b, i)
        changed = sum(left[n:n+3] != right[n:n+3] for n in range(0, len(left), 3))
        comparisons.append({"pose": i, "different_pixels": changed, "total_pixels": len(left)//3})
    return comparisons


def test(args, data, folder):
    mesa = args.build / "mesa" / "opengl32.dll"
    candidate = args.candidate or (args.build / "thpu_matrix.dll")
    data["candidate"] = info = inspect_driver(candidate)
    if info["sha256"] != (args.sha256 or TILE_SHA).lower():
        raise ValueError("Candidate digest differs. Pass --candidate and its trusted --sha256 for another build.")
    if not info["wgl_candidate"]:
        data["whole_viewport"] = "NO_OPENGL_VIEWPORT_PROVIDER"
        data["reason"] = "The candidate cannot supply the required Windows OpenGL interface."
    elif info["sha256"] == MESA_SHA:
        data["whole_viewport"] = "REFERENCE_DRIVER_AS_CANDIDATE"
    else:
        data["whole_viewport"] = "RUNTIME_EVIDENCE_REQUIRED"
    print("Candidate check:", data["whole_viewport"], flush=True)
    write_report(folder / "verdict.json", data)
    if args.inspect_only:
        return
    if os.name != "nt":
        raise OSError("Live Windows A/B requires a Windows desktop. Use --inspect-only on other hosts.")
    if digest(mesa) != MESA_SHA:
        raise ValueError(f"Expected the verified offline Mesa DLL at {mesa}.")
    # Both runs get the same exe, probe and window options. Only the private
    # opengl32.dll and process-local provider selection differ between runs.
    with tempfile.TemporaryDirectory(prefix="ThPU-Viewport-") as stage:
        exe = stage_blender(args.blender, Path(stage))
        data["blender_exe_sha256"] = digest(exe)
        print("A: opening a temporary Blender window for the Mesa comparison.", flush=True)
        data["mesa_control"] = {"status": "ATTEMPTED"}
        ref = run_frames(exe, mesa, folder / "A-Mesa", control=True)
        data["mesa_control"] = {"status": "COMPLETE", "renderer": ref["renderer"], "version": ref["version"]}
        if data["whole_viewport"] != "RUNTIME_EVIDENCE_REQUIRED":
            return
        print("B: opening the same viewport with the specified candidate provider.", flush=True)
        got = run_frames(exe, candidate, folder / "B-candidate", control=False)
        data["frame_comparison"] = compare(ref, got, folder)
        data["candidate_renderer"] = got["renderer"]
        if any(name in got["renderer"].lower() for name in
               ("llvmpipe", "softpipe", "swrast", "swiftshader", "nvidia", "radeon", "intel", "gdi generic", "microsoft basic")):
            data["whole_viewport"] = "OTHER_RENDERER_REPORTED"
        elif info["forwarded_exports"]:
            data["whole_viewport"] = "FORWARDED_EXPORTS_REVIEW_REQUIRED"
        elif any(item["different_pixels"] for item in data["frame_comparison"]):
            data["whole_viewport"] = "FRAMES_DIFFER_REVIEW_REQUIRED"
        else:
            data["whole_viewport"] = "FRAMES_MATCH_BACKEND_OWNERSHIP_UNVERIFIED"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_build = Path.home() / "Documents/AnharmonicLabs/ThPU-OptiPlex/windows-build"
    parser.add_argument("--build", type=Path, default=default_build)
    parser.add_argument("--blender", type=Path, default=Path(os.getenv("ProgramFiles", "C:/Program Files"))
                        / "Blender Foundation/Blender 5.2/blender.exe")
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--candidate", type=Path, help="Trusted standalone x64 OpenGL driver DLL")
    parser.add_argument("--sha256", help="Required for a user-supplied candidate")
    parser.add_argument("--results", type=Path, default=Path(os.getenv("LOCALAPPDATA", tempfile.gettempdir()))
                        / "AnharmonicLabs/ThPU-Viewport-Test")
    args = parser.parse_args()
    if bool(args.candidate) != bool(args.sha256):
        parser.error("--candidate and --sha256 must be supplied together")
    args.results.mkdir(exist_ok=True, parents=True)
    folder = Path(tempfile.mkdtemp(prefix="run-", dir=args.results)).resolve()
    print("Run evidence:", folder, flush=True)
    data = {"whole_viewport": "NOT_EVALUATED", "mesa_control": {"status": "NOT_RUN"},
            "scope": "Blender 5.2 Windows x64 application-local OpenGL viewport"}
    try:
        test(args, data, folder)
    except Exception as exc:
        data["test_error"] = str(exc)
        print("Test error:", exc, file=sys.stderr)
    finally:
        write_report(folder / "verdict.json", data)
        print("Whole viewport:", data["whole_viewport"])
        print("Result:", folder / "verdict.json")
    return 1 if "test_error" in data else 0


if __name__ == "__main__":
    raise SystemExit(main())
