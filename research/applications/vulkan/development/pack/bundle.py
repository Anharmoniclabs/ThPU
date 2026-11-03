"""Package the verified source, a single-cell notebook and an optional run archive."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import textwrap
import zipfile

SRC = Path(__file__).resolve().parents[1]
TILE = SRC.parent/'live35/tile'
NOTE = 'AnharmonicLabs_ThPU_Vulkan.ipynb'
ARCHIVE = 'ThPU_Vulkan_Source_and_Evidence.zip'
INTRO = """# Vulkan draw calls on the AnharmonicLabs ThPU

Run the single cell on an **x86-64 Linux CPU** Colab runtime. The first run installs any missing compiler, Vulkan loader, headers and Mesa software driver, then downloads a checksum-pinned Verilator wheel. The ThPU RTL, shader modules, experimental userspace Vulkan driver and test client are embedded.

Set **quadrant_tiles** to four unique IDs from 0 through 3, in top-left, top-right, bottom-left, bottom-right order. The client submits seven triangles and SPIR-V shaders using the system Vulkan loader. The runner draws with Mesa, draws with the ThPU using your mapping, permutes that mapping, and compares the readback images. It also changes the fragment shader’s RGB gains and checks that an unsupported shader is rejected.

The tile RTL calculates products for triangle coverage and RGB shading. Host code assembles commands, combines partial products, interpolates color, and manages memory. This experimental path covers the demonstrated offscreen draw and two shader patterns. Its address decoder and four tile endpoints execute in RTL emulation. For the separate board transport, see `fabric/BOARD.md` in the source ZIP. Physical board measurements require the matching register block, bus integration and host mapping.

The cell prints each routing result, per-tile counters and the comparison against Mesa. Its output folder contains the raw RGBA8 readbacks and JSON report.
"""
README = """# ThPU Vulkan transfer prototype

The executable path is a Linux Vulkan installable client driver (ICD). A Vulkan program issues one offscreen triangle-list draw; the OS loader selects this implementation using the process-local ICD manifest. Four emulated RTL instances accept addressed commands. The application invokes no ThPU-specific rendering API.

## Reproduce

On x86-64 Debian or Ubuntu with Python 3 and pip, install the distribution packages `g++ make libvulkan-dev mesa-vulkan-drivers`. From this directory run:

    python3 run.py --cache ./thpu_vulkan_cache --tile-map 0,1,2,3

Use `--install-deps` as root to install missing packages. No persistent Vulkan ICD is installed. The checksum-pinned Verilator wheel is downloaded to the local build cache. The runner's `--tile-map` sets top-left, top-right, bottom-left and bottom-right tile IDs, respectively. Every pair of routing runs must produce the exact same RGBA8 bytes on the two ThPU mappings. Mesa coverage must match, and the maximum color error may be one 8-bit channel step. All unsupported shader programs outside the documented recognized patterns are intended to be rejected. The negative control changes fragment multiplication to addition.

## Source layout

- `client/` contains the Vulkan application.
- `front/` accepts the implemented Vulkan calls and passes the SPIR-V modules and draw parameters into the backend.
- `shader/` contains GLSL, SPIR-V for Vulkan 1.0, and shader validation/lowering. The supplied modules were built with glslangValidator 12.0.0 using `glslangValidator -g0 --target-env vulkan1.0 -o program.spv program`.
- `tiles/` assigns raster regions and issues the coverage and fragment products.
- `fabric/` contains the four addressed RTL endpoints, register interface, and host transport.
- `hwqa/` contains the board-facing AXI4-Lite wrapper and its hardware checks. These are optional for the Colab emulation.\n- `fabric/BOARD.md` explains the physical board transport and register interface.\n- `tile/` contains the unmodified compute tile RTL and its recorded upstream origin and license information.
- `evidence/`, when present, contains the verification report, driver traces and raw frame readbacks. The output directory also includes a driver-comparison view as a PNG.

The frame target is offscreen RGBA8. The host handles command collection, clipping restrictions, interpolation and buffer movement. The reproduction runner pins its own CPU/RTL-emulation backend for each process. Extending this to a physical board requires a bus-connected register block, working host mapping and separate on-board measurements.
"""

def add(z, name, data):
    info = zipfile.ZipInfo(str(name),(2026,1,1,0,0,0))
    info.compress_type = zipfile.ZIP_DEFLATED
    z.writestr(info,data)


def source_entries():
    result = {'run.py':(SRC/'pack/run.py').read_bytes(), 'README.md':README.encode()}
    for sub in ('client','front','tiles','shader','fabric','hwqa'):
        for p in sorted((SRC/sub).rglob('*')):
            if p.is_file() and p.suffix in {'.h','.cpp','.sv','.py','.vert','.frag','.spv','.md','.sh','.json'}:
                result[str(p.relative_to(SRC))] = p.read_bytes()
    for p in sorted(TILE.rglob('*')):
        if p.is_file() and p.suffix in {'.h','.cpp','.sv','.py','.json'}:
            result[str(Path('tile')/p.relative_to(TILE))] = p.read_bytes()
    return result


def emit(out, evidence):
    out.mkdir(parents=True,exist_ok=True)
    entries = source_entries()
    blob = io.BytesIO()
    with zipfile.ZipFile(blob,'w') as z:
        for n,data in entries.items(): add(z,n,data)
    packed = blob.getvalue()
    b64 = '\n'.join(textwrap.wrap(base64.b64encode(packed).decode(),100))
    code = '''#@title Draw with the AnharmonicLabs ThPU { display-mode: "form" }
quadrant_tiles = "0,1,2,3" #@param {type:"string"}
import base64, hashlib, io, json, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
blob = base64.b64decode("""__DATA__""")
if hashlib.sha256(blob).hexdigest() != "__SHA__":
    raise ValueError("The embedded source bundle was truncated or edited.")
base = Path("/content") if Path("/content").is_dir() else Path.cwd()
cache = Path(os.environ.get("THPU_VULKAN_CACHE", base/"thpu_vulkan_cache")).resolve()
cache.mkdir(parents=True, exist_ok=True)
src = Path(tempfile.mkdtemp(dir=cache, prefix="source_"))
with zipfile.ZipFile(io.BytesIO(blob)) as z:
    if any(Path(n).is_absolute() or ".." in Path(n).parts for n in z.namelist()):
        raise ValueError("Invalid source member.")
    z.extractall(src)
# Stream progress and retain the exact path to this run (safe if other runs exist).
argv = [sys.executable, "-u", str(src/"run.py"), "--cache", str(cache), "--tile-map", quadrant_tiles]
if os.geteuid() == 0 and Path("/content").is_dir():
    argv.append("--install-deps")
out = None
with subprocess.Popen(argv, stdout=subprocess.PIPE, text=True) as proc:
    for line in proc.stdout:
        print(line, end="", flush=True)
        if line.startswith("Output directory: "):
            out = Path(line.split(": ", 1)[1].strip())
    status = proc.wait()
if status or out is None:
    raise RuntimeError(f"Graphics transfer run failed (exit {status}); see the preceding output.")
from PIL import Image, ImageDraw
try:
    from IPython.display import display
except ImportError:
    def display(im):
        print("Frame comparison saved to", out/"comparison.png")
report = json.loads((out/"report.json").read_text())
w, h = report["reference"]["width"], report["reference"]["height"]
panels = [("mesa.rgba","Mesa reference"),("thpu_0.rgba","ThPU mapped draw"),
          ("thpu_alt.rgba","ThPU altered shader")]
view = Image.new("RGB",(len(panels)*w*3, h*3+30),"#192131")
draw = ImageDraw.Draw(view)
for i,(name,title) in enumerate(panels):
    im = Image.frombytes("RGBA",(w,h),(out/name).read_bytes()).convert("RGB")
    view.paste(im.resize((w*3,h*3), Image.Resampling.NEAREST),(i*w*3,26))
    draw.text((i*w*3+6,6),title,fill="white")
view.save(out/"comparison.png")
display(view)
print("Evidence folder", out)
'''.replace('__DATA__',b64).replace('__SHA__',hashlib.sha256(packed).hexdigest())
    compile(code,NOTE,'exec')
    doc = dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},cells=[
        dict(id='intro',cell_type='markdown',metadata={},source=INTRO.splitlines(True)),
        dict(id='draw',cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))])
    (out/NOTE).write_text(json.dumps(doc,indent=1,ensure_ascii=False)+'\n')
    with zipfile.ZipFile(out/ARCHIVE,'w') as z:
        for n,data in entries.items(): add(z,n,data)
        if evidence:
            for p in sorted(evidence.iterdir()):
                if p.is_file() and (p.suffix in {'.rgba','.txt','.png'} or p.name in {'report.json','hardware.json'}):
                    add(z,'evidence/'+p.name,p.read_bytes())
    print(out/NOTE)
    print(out/ARCHIVE)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--evidence',type=Path)
    args=parser.parse_args()
    emit(args.out,args.evidence)
