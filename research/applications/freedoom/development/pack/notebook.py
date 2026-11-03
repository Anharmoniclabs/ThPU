from pathlib import Path
import base64,hashlib,io,json,textwrap,zipfile

root=Path(__file__).resolve().parents[1]
workspace=root.parent
release=workspace/"output/AnharmonicLabs_ThPU_Freedoom.ipynb"
tmp=io.BytesIO()
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as bundle:
    sources=[(root/n,n) for n in ['provision.py','adapter/tdoom.c','adapter/render_math.cpp',
                                 'ui/play.py','ui/controls.js','qa/replay.py']]
    tile=workspace/'live35/tile'
    sources.extend((p,'tile/'+str(p.relative_to(tile))) for p in sorted(tile.rglob('*'))
                   if p.is_file() and p.suffix in ('.cpp','.h','.json','.sv','.py'))
    for path,member in sources:
        d=zipfile.ZipInfo(member,(2026,1,1,0,0,0))
        d.compress_type=zipfile.ZIP_DEFLATED
        bundle.writestr(d,path.read_bytes())
blob=tmp.getvalue()
intro="""# Play Freedoom on the AnharmonicLabs ThPU emulator

Run the single cell in a connected x86-64 Linux Colab CPU runtime. Leave **Play** selected, wait for the build, then click **Start game** and click the playfield. Use **W/S** to move, **A/D** to strafe, **←/→** to turn, **Space** to fire and **E** to use a door. Touch controls are below the playfield. **Pause** freezes the game. **Stop** ends the session. This build starts in MAP01 with sound disabled.

Freedoom Phase 2 provides the campaign and art. DoomGeneric runs game logic, AI, collision, texture lookup and the CPU portion of the renderer. The emulated ThPU computes fixed-point products used for walls, planes and sprites and applies a four-neighbor sharpening pass before frames are sent to the browser. The host combines the tile’s integer partial products. Pixels render at 320 × 200. Colab network latency affects how responsive the controls feel.

**Replay and compare** repeats six seconds of movement and firing through the host reference and through the ThPU. It checks every RGBA frame and player state, prints the instruction counts, and saves the capture and JSON report in the displayed folder. Both modes use the same sharpening pass. The timings cover game-worker frame requests; they exclude the browser. This notebook fetches the version-pinned game assets, engine source and build tool on first run. It does not use an LLM checkpoint.

[Freedoom project and licenses](https://freedoom.github.io/about.html) · [Pinned DoomGeneric source](https://github.com/ozkl/doomgeneric/tree/e257a09527062bfb986b6e5e0780839b6cbd5b71)"""
code='''#@title Freedoom Phase 2 · CPU + ThPU { display-mode: "form" }
action = "Play" #@param ["Play", "Replay and compare"]
import base64, hashlib, importlib.util, io, json, os, platform, subprocess, sys, tempfile, zipfile
from pathlib import Path

if platform.system() != "Linux" or platform.machine() not in ("x86_64","amd64"):
    raise RuntimeError("Use a Linux x86-64 Colab CPU runtime.")
if action not in {"Play","Replay and compare"}:
    raise ValueError("Choose Play or Replay and compare.")
if action == "Play":
    from google.colab import output
if "_thpu_freedoom_ui" in globals():
    _thpu_freedoom_ui._close_active()
blob = base64.b64decode("""BLOB""")
if hashlib.sha256(blob).hexdigest() != "DIGEST":
    raise ValueError("The source bundle was truncated or changed.")
base = Path("/content") if Path("/content").is_dir() else Path.cwd()
cache = Path(os.environ.get("THPU_FREEDOOM_CACHE", base/"thpu_freedoom_cache")).resolve()
cache.mkdir(parents=True, exist_ok=True)
src = Path(tempfile.mkdtemp(prefix="src_", dir=cache))
with zipfile.ZipFile(io.BytesIO(blob)) as z:
    if any(Path(n).is_absolute() or ".." in Path(n).parts for n in z.namelist()):
        raise ValueError("Invalid source path.")
    z.extractall(src)

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

tile_cache = Path(os.environ.get("THPU_FREEDOOM_TILE_CACHE", cache/"tile_build"))
prior = base/"anharmonic_live35/tile_build"
if prior.is_dir() and "THPU_FREEDOOM_TILE_CACHE" not in os.environ:
    tile_cache = prior
print("Preparing the original emulated ThPU tile…", flush=True)
p = subprocess.run([sys.executable, src/"tile/build_tile.py", tile_cache], text=True,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
if p.returncode:
    raise RuntimeError("Tile build failed.\\n" + p.stdout[-4000:])
tile = Path(p.stdout.strip().splitlines()[-1]).resolve(strict=True)
builder = load_module("_thpu_freedoom_build", src/"provision.py")
lib, wad = builder.prepare(cache, src/"adapter/tdoom.c", src/"tile/host/native", tile)
_thpu_freedoom_ui = load_module("_thpu_freedoom_ui", src/"ui/play.py")
if action == "Play":
    _thpu_freedoom_ui.start(lib, wad)
else:
    run_dir = Path(tempfile.mkdtemp(prefix="map01_", dir=cache))
    subprocess.run([sys.executable, "-u", src/"qa/replay.py", lib, wad, run_dir], check=True)
    print("Report:", run_dir/"report.json")
    print("Raw frames:", run_dir/"tile.rgba")
'''.replace('BLOB','\n'.join(textwrap.wrap(base64.b64encode(blob).decode(),width=100))).replace('DIGEST',hashlib.sha256(blob).hexdigest())
compile(code,'freedoom_cell','exec')
note=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),colab=dict(name=release.name)),cells=[
    dict(id='overview',cell_type='markdown',metadata={},source=intro.splitlines(True)),
    dict(id='playmap',cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))])
release.write_text(json.dumps(note,ensure_ascii=False,indent=1)+'\n')
print(release,release.stat().st_size)
