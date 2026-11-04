"""AnharmonicLabs ThPU graphics and language runtime launcher. Python 3.9+."""
import argparse
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
MESA = "e833d30337077e5890bf6a7147b7f2d27526b6f4647b32d8c8151fc57860c7f2"


@contextmanager
def session_directory(prefix="ThPU-session-"):
    """Retry transient Windows executable locks when retiring our own staging."""
    temporary = tempfile.TemporaryDirectory(prefix=prefix)
    target = Path(temporary.name).resolve()
    if target.parent != Path(tempfile.gettempdir()).resolve() or not target.name.startswith(prefix):
        raise RuntimeError('Unexpected staging directory; refusing cleanup')
    try:
        yield str(target)
    finally:
        for attempt in range(21):
            try:
                temporary.cleanup()
                break
            except PermissionError:
                if os.name != 'nt' or attempt == 20:
                    raise
                time.sleep(.5)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def find_blender(requested):
    if requested:
        p = Path(requested).expanduser().resolve()
    else:
        found = shutil.which("blender")
        base = Path(os.getenv("ProgramFiles", "C:/Program Files"))
        p = Path(found) if found else base / "Blender Foundation/Blender 5.2/blender.exe"
    if not p.is_file():
        raise ValueError("Specify your Blender 5.2 executable with --blender.")
    return p


def staged_blender(exe, stage, mesa):
    if stage.resolve().is_relative_to(exe.parent.resolve()):
        raise ValueError("Temporary staging must be outside the installed Blender folder.")
    if not mesa.is_file() or sha(mesa) != MESA:
        raise ValueError(f"Expected the verified x64 llvmpipe driver at {mesa}. Use --mesa PATH.")
    cmd = [str(Path(os.environ["SystemRoot"])/"System32/robocopy.exe"), str(exe.parent),
           str(stage), "/E", "/XJ", "/R:1", "/W:1", "/NFL", "/NDL", "/NJH",
           "/NJS", "/NP", "/XF", "opengl32.dll"]
    if subprocess.run(cmd, check=False).returncode >= 8:
        raise RuntimeError("Could not stage the Blender installation.")
    shutil.copyfile(mesa, stage/"opengl32.dll")
    target = stage / exe.name
    if sha(target) != sha(exe) or sha(stage/"opengl32.dll") != MESA:
        raise RuntimeError("Staged binary failed integrity check.")
    return target


def graphics(action, args):
    p=argparse.ArgumentParser(prog=f"thpu.py {action}")
    p.add_argument("--blender", default=os.getenv("BLENDER_BIN"))
    p.add_argument("--scene", type=Path, help="Existing .blend file; default is the four-tile demo")
    packaged_mesa = ROOT / "display/mesa/opengl32.dll"
    known_mesa = Path.home() / "Documents/AnharmonicLabs/ThPU-OptiPlex/windows-build/mesa/opengl32.dll"
    p.add_argument("--mesa", type=Path, default=packaged_mesa if packaged_mesa.is_file() else known_mesa,
                   help="Verified Windows software OpenGL provider for interactive mode")
    if action=="render":
        p.add_argument("--out", type=Path, required=True, help="New PNG output path")
    opt=p.parse_args(args)
    exe=find_blender(opt.blender)
    if opt.scene and (not opt.scene.is_file() or opt.scene.suffix.lower()!=".blend"):
        p.error("--scene must be an existing .blend project")
    env=os.environ.copy()
    env.update(THPU_DEMO_SCENE="0" if opt.scene else "1",THPU_FRAME_HASH="1")
    if action=="render":
        output=opt.out.expanduser().resolve()
        if output.suffix.lower()!=".png" or output.exists() or Path(str(output)+".json").exists():
            p.error("--out must be a fresh .png path; select another filename")
        output.parent.mkdir(parents=True,exist_ok=True)
        env["THPU_STILL_OUT"]=str(output)
    with session_directory() as temp:
        work=Path(temp)
        config=work/"profile/config"
        config.mkdir(parents=True)
        env.update(BLENDER_USER_CONFIG=str(config), BLENDER_USER_RESOURCES=str(config.parent))
        if action=="viewport" or os.name=="nt":
            env.update(LIBGL_ALWAYS_SOFTWARE="1",GALLIUM_DRIVER="llvmpipe")
            for key in ("MESA_GL_VERSION_OVERRIDE","MESA_GLSL_VERSION_OVERRIDE"):
                env.pop(key,None)
        if os.name=="nt":
            exe=staged_blender(exe, work/"Blender", opt.mesa)
        cmd=[str(exe)]
        if action=="render":
            cmd+=["--background"]
        cmd+=["--factory-startup","--disable-autoexec"]
        if action=="viewport":
            cmd+=["--gpu-backend","opengl"]
        if opt.scene:
            cmd.append(str(opt.scene.resolve()))
        cmd+=["--python-exit-code","11","--python",str(ROOT/"open_in_blender.py")]
        return subprocess.run(cmd,env=env,check=False).returncode


def main():
    actions={"render","viewport","story","chat35"}
    if len(sys.argv)<2 or sys.argv[1] in ("--help","-h"):
        print("python thpu.py render --out new.png [--scene my.blend] [--blender PATH]\n"
              "python thpu.py viewport [--scene my.blend] [--blender PATH]\n"
              'python thpu.py story --prompt "Once upon a time" --tokens 24\n'
              'python thpu.py chat35 --model /path/to/Command-R-Q2_K.gguf --prompt "Your question" --max-tokens 32\n'
              "Use --help after any command for more options.")
        return 0
    action=sys.argv[1]
    if action not in actions:
        raise ValueError(f"Unknown command {action}. Try --help.")
    if action in ("render","viewport"):
        return graphics(action,sys.argv[2:])
    path=ROOT/("small_lm" if action=="story" else "llm")/"run.py"
    return subprocess.run([sys.executable,str(path),*sys.argv[2:]],check=False).returncode


if __name__=="__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"ThPU launcher: {error}")
