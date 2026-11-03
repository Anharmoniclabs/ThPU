"""Assemble portable CPU OpenArena driver sources, single-cell Colab runner and optional evidence."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import textwrap
import zipfile

ROOT=Path(__file__).resolve().parents[1]
NOTE='AnharmonicLabs_ThPU_OpenArena.ipynb'
ZIP='ThPU_OpenArena_Source_and_Evidence.zip'
INTRO="""# Stock OpenArena on the CPU-hosted ThPU

Run the single cell on an x86-64 Linux **CPU** Colab runtime. It installs the distribution’s OpenArena game and assets on first use (~420 MB of game downloads on the tested Ubuntu release), builds the ThPU software instruction emulator, and replays the original `demo088-test1` included with the game. Choose **Replay official demo** to reproduce the comparison, or **Play live in Colab** to open an interactive match. For live play, click **Start** and focus the game. Keep the runtime connected. The 120-frame replay default is about six seconds of in-game time.

OpenArena submits actual OpenGL draw commands. For supported indexed perspective draws, the adapter sends the scene’s model-view matrix products to four emulated tiles. The returned eye-space vertices go to Mesa’s CPU renderer, which handles clipping, textured rasterization and fragment processing. The remaining draws use Mesa unchanged. All work shares the host CPU. This release exercises unmodified OpenArena on Linux using its OpenGL 1 renderer.

The cell captures matching gameplay frames for native Mesa, CPU + ThPU, and a control that deliberately shifts geometry returned by the ThPU. It also repeats the native run and compares against a CPU version of the same matrix split. It validates camera and game time before comparing images and reports the tile instruction counts and image differences. The video plays back at game time. Browser display and live FPS are separate.
"""
README="""# OpenArena with the AnharmonicLabs ThPU software emulator

## Run

On x86-64 Debian/Ubuntu Linux with Python 3, pip, Pillow and NumPy, install `g++ ffmpeg openarena ioquake3 libegl-mesa0 libgl1-mesa-dri`. Unzip this archive and run:

    python3 run.py --action replay --frames 120

Headless replay uses SDL’s offscreen video backend and Mesa llvmpipe. On a desktop Linux session with a display, launch the stock game window on a local map with:

    python3 run.py --action play

Run the full original timedemo through the native and tile paths with `python3 run.py --action timedemo`. The game emits its own frame count and throughput, which the runner records in `performance.json`. Each replay process uses two llvmpipe workers. Perform this measurement on an otherwise idle machine; the capture comparison measures visual behavior separately.

For desktop play, move with W/A/S/D, look with the mouse, shoot with the primary button and press Esc for the game menu. Logs and a fresh per-run game home are kept in the printed output folder. The runner requests software OpenGL. It does not replace your system-wide graphics driver. Set `--cache PATH` to change where the runner stores artifacts. Debian/Ubuntu package versions and renderer behavior may vary. The report contains the exact engine, renderer and data-package fingerprints used here.

## How the game uses ThPU

The unmodified OpenArena/ioquake3 executable, stock renderer shared object, maps, models, textures and demo come from the distribution game packages. The process-local OpenGL interposer intercepts supported original scene draws. CPU code packs model-view matrix and vertex operands into tile instructions. The four-address software emulator executes the fixed-point multiplies, then host code assembles products and sums. The draw call consumes the returned eye-space vertex buffer. Mesa continues to handle projection and clipping downstream, rasterization, textures and pixel shading. The ThPU is a software instruction backend on the same CPU; this build has no Verilator, FPGA, LLM, or cloud gaming service dependency.

The controlled run deliberately changes the returned positions before the stock renderer consumes them. Compare it with the normal run to see the effect. The CPU-only baseline keeps the original renderer’s transform. Some pixels can differ due to floating-point order/rounding at geometry and texture boundaries. Review the measured differences from the exact packaged replay.

## Contents

- `driver/` wraps the supported stock OpenGL draw and vertex inputs.
- `math/` lowers matrix products to four addressed tile instruction streams.
- `emulator/` implements the CPU-hosted functional ThPU ISA.
- `include/` contains the ThPU native instruction ABI and fabric declarations.
- `game/` launches the distribution’s stock engine and requests the shipped demo.
- `qa/` captures real presented frames, matches camera and game time, and compares pixels.
- `evidence/`, if present, contains the captured report, video or frame previews and stats from the completed run.

Third-party game and Mesa binaries are installed from the user’s configured package repositories. Their licenses, credits and source information are provided by those packages. The included original ThPU ABI and tile design provenance refer to Anharmoniclabs/ThPU revision `b843cb324db8c1a8680a6f87a6687491d9fcdf60`.
"""
def put(z,name,content):
    meta=zipfile.ZipInfo(str(name),(2026,1,1,0,0,0))
    meta.compress_type=zipfile.ZIP_DEFLATED
    z.writestr(meta,content)

def entries():
    e={'README.md':README.encode(),'run.py':(ROOT/'pack/run.py').read_bytes(),
       'include/fabric.h':(ROOT.parent/'gtransfer/fabric/fabric.h').read_bytes(),
       'include/tgpu_host.h':(ROOT.parent/'live35/tile/host/native/tgpu_host.h').read_bytes(),
       'include/TILE_ORIGIN.json':(ROOT.parent/'live35/tile/ORIGIN.json').read_bytes()}
    for folder in ['emulator','math','driver','game','qa','ui']:
        for f in sorted((ROOT/folder).rglob('*')):
            if f.is_file() and f.suffix in {'.h','.cpp','.py','.js','.md','.sh','.json'}:
                e[str(f.relative_to(ROOT))]=f.read_bytes()
    return e

CELL='''#@title Run stock OpenArena on your ThPU { display-mode: "form" }
action = "Replay official demo" #@param ["Replay official demo", "Play live in Colab"]
gameplay_frames = 120 #@param {type:"integer"}
from pathlib import Path
import base64, hashlib, io, json, os, subprocess, sys, tempfile, zipfile
payload=base64.b64decode("""PAYLOAD""")
if hashlib.sha256(payload).hexdigest() != "DIGEST":
    raise ValueError("Embedded source was truncated or changed.")
if action not in {"Replay official demo","Play live in Colab"}:
    raise ValueError("Choose a listed action.")
if "_openarena_live" in globals():
    _openarena_live.stop()
if type(gameplay_frames) is not int or not 2<=gameplay_frames<=360:
    raise ValueError("Choose 2 through 360 gameplay frames.")
root=Path("/content") if Path("/content").is_dir() else Path.cwd()
cache=Path(os.environ.get("THPU_OPENARENA_CACHE",root/"thpu_openarena_cache")).resolve()
cache.mkdir(parents=True,exist_ok=True)
src=Path(tempfile.mkdtemp(prefix="src_",dir=cache))
with zipfile.ZipFile(io.BytesIO(payload)) as z:
    if any(Path(n).is_absolute() or ".." in Path(n).parts for n in z.namelist()):
        raise ValueError("Invalid path in source bundle.")
    z.extractall(src)
argv=[sys.executable,"-u",str(src/"run.py"),"--cache",str(cache),"--frames",str(gameplay_frames),"--action",
      "build" if action=="Play live in Colab" else "replay"]
if os.geteuid()==0 and Path("/content").is_dir(): argv.append("--install-deps")
out=None
with subprocess.Popen(argv,stdout=subprocess.PIPE,text=True) as job:
    for line in job.stdout:
        print(line,end="",flush=True)
        if line.startswith("Output directory: "):
            out=Path(line.split(": ",1)[1].strip())
    status=job.wait()
if status or out is None:
    raise RuntimeError(f"Game run exited {status}; see the preceding output.")
if action=="Play live in Colab":
    import importlib.util
    sys.path.insert(0,str(src))
    info=json.loads((out/"build.json").read_text())
    from game.launch import paths as _stock_game_paths
    spec=importlib.util.spec_from_file_location("_thpu_openarena_live",src/"ui/live.py")
    _openarena_live=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_openarena_live)
    _openarena_live.start(_stock_game_paths(info["sysroot"]),Path(info["driver"]),out)
else:
    comparison=out/"comparison"
    print("Comparison and evidence:",comparison)
    try:
        from IPython.display import display,Video,Image
    except ImportError:
        print("Replay video:",comparison/"replay.mp4")
    else:
        display(Image(filename=str(comparison/"comparison.png")))
        display(Video(filename=str(comparison/"replay.mp4"),embed=True))

'''

def emit(directory,evidence=None):
    source=entries()
    tmp=io.BytesIO()
    with zipfile.ZipFile(tmp,'w') as z:
        for n,data in source.items(): put(z,n,data)
    raw=tmp.getvalue(); b64='\n'.join(textwrap.wrap(base64.b64encode(raw).decode(),100))
    code=CELL.replace('PAYLOAD',b64).replace('DIGEST',hashlib.sha256(raw).hexdigest())
    compile(code,NOTE,'exec')
    doc=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec={'display_name':'Python 3','language':'python','name':'python3'}),
             cells=[dict(id='guide',cell_type='markdown',metadata={},source=INTRO.splitlines(True)),
                    dict(id='openarena',cell_type='code',metadata={},outputs=[],execution_count=None,source=code.splitlines(True))])
    directory.mkdir(parents=True,exist_ok=True)
    (directory/NOTE).write_text(json.dumps(doc,ensure_ascii=False,indent=1)+'\n')
    with zipfile.ZipFile(directory/ZIP,'w') as z:
        for n,data in source.items(): put(z,n,data)
        if evidence:
            for f in sorted(evidence.rglob('*')):
                rel=f.relative_to(evidence)
                if f.is_file() and (str(rel) in {'build.json','full_timedemo.json'} or
                        rel.parts[0]=='comparison' and f.suffix in {'.json','.png','.mp4'} or
                        len(rel.parts)==2 and rel.name in {'final_stats.json','before_stats.json','frames.jsonl','capture.done'}):
                    put(z,'evidence/'+str(rel),f.read_bytes())
    return directory/NOTE,directory/ZIP

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path);parser.add_argument('--evidence',type=Path)
    args=parser.parse_args()
    print(*emit(args.out,args.evidence),sep='\n')
