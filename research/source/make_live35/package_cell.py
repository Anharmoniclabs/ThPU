import base64
import hashlib
import io
import json
import textwrap
import zipfile
from pathlib import Path
root = Path(__file__).resolve().parents[1]
src = root / "live35"
dst = root / "ThPU_CommandR_35B_Live_Tile_Cell.py"
files = [src / n for n in ('runner.py','audit35.cpp')]
files += [p for p in sorted((src/'tile').rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.so','.pyc','.o')]
buf = io.BytesIO()
with zipfile.ZipFile(buf, 'w') as z:
    for p in files:
        info=zipfile.ZipInfo(p.relative_to(src).as_posix(), date_time=(2026,11,3,0,0,0))
        z.writestr(info,p.read_bytes(), compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
raw = buf.getvalue()
prefix = '''#@title AnharmonicLabs · Command-R 35B live simulated-tile test
# Paste this entire file into one Google Colab CPU cell and run it.
# Optional: reuse the exact c4ai-command-r-v01-Q2_K.gguf already on this runtime.
MODEL_PATH = "" #@param {type:"string"}
DOWNLOAD_EVIDENCE = True #@param {type:"boolean"}

import base64
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

# The text below contains the pinned tile RTL, its host interface, the
# live llama.cpp backend, and the run controller. It contains no weights.
PAYLOAD = (
'''
suffix = '''
)
payload = base64.b64decode(PAYLOAD, validate=True)
digest = hashlib.sha256(payload).hexdigest()
if digest != EXPECTED_PAYLOAD:
    raise RuntimeError("Incomplete source package. Copy the complete cell again.")
base = Path("/content") if Path("/content").is_dir() else Path.cwd()
source_dir = base / "thpu35_live_sources" / digest[:16]
source_dir.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for name in archive.namelist():
        target = source_dir / name
        if not target.resolve().is_relative_to(source_dir.resolve()):
            raise RuntimeError("Invalid source path.")
        target.parent.mkdir(parents=True, exist_ok=True)
        data = archive.read(name)
        if not target.is_file() or target.read_bytes() != data:
            target.write_bytes(data)

env = os.environ.copy()
if MODEL_PATH.strip():
    env["MODEL_PATH"] = MODEL_PATH.strip()
export_dir = Path(tempfile.mkdtemp(prefix="thpu35_live_result_", dir=base))
bundle = export_dir / "evidence.zip"
env["THPU_BUNDLE_PATH"] = str(bundle)
print("Starting the live Command-R 35B comparison. Build and inference logs follow.", flush=True)
try:
    subprocess.run([sys.executable, "-u", str(source_dir / "runner.py")], env=env, check=True)
finally:
    if bundle.is_file():
        print("Evidence:", bundle, flush=True)
        if DOWNLOAD_EVIDENCE:
            try:
                from google.colab import files
            except ImportError:
                pass
            else:
                files.download(str(bundle))
'''
chunks = textwrap.wrap(base64.b64encode(raw).decode("ascii"), 100,break_on_hyphens=False)
text=prefix+"\n".join("    "+repr(x) for x in chunks)+"\n"+suffix.replace("EXPECTED_PAYLOAD",repr(hashlib.sha256(raw).hexdigest()))
compile(text,str(dst),'exec')
dst.write_text(text)
print(dst,len(text.encode()),hashlib.sha256(text.encode()).hexdigest(),[str(p.relative_to(src)) for p in files])
