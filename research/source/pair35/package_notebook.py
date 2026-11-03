"""Package the all-layer width comparison as a single reproducible Colab cell."""
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent
src = [root / name for name in ("audit35.cpp","runner.py","base_runner.py")]
src += [p for p in sorted((root/"tile").rglob("*")) if p.is_file()
        and not {"__pycache__","build"}.intersection(p.relative_to(root).parts)]
buf=io.BytesIO()
with zipfile.ZipFile(buf,"w") as z:
    for p in src:
        z.writestr(zipfile.ZipInfo(p.relative_to(root).as_posix(),date_time=(2026,11,3,0,0,0)),
                   p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
compressed=buf.getvalue()
code='''#@title Live Command-R 35B: per-head and per-pair scaling
# Optional path to the verified Q2_K checkpoint; leave empty to reuse the default cache.
MODEL_PATH = "" #@param {type:"string"}
import base64, hashlib, io, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
archive=base64.b64decode(__DATA__)
if hashlib.sha256(archive).hexdigest()!=__HASH__: raise ValueError("Source checksum mismatch")
base=Path("/content") if Path("/content").is_dir() else Path.cwd()
run_dir=Path(tempfile.mkdtemp(prefix="pair35_export_",dir=base))
src=run_dir/"src"
with zipfile.ZipFile(io.BytesIO(archive)) as z: z.extractall(src)
bundle=run_dir/"ThPU_Pair35_live_evidence.zip"
env={**os.environ,"THPU_BUNDLE_PATH":str(bundle)}
if MODEL_PATH.strip(): env["MODEL_PATH"]=MODEL_PATH.strip()
print("Run log:",run_dir/"experiment.log",flush=True)
with (run_dir/"experiment.log").open("w") as log:
    with subprocess.Popen([sys.executable,"-u",str(src/"runner.py")],env=env,
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace") as proc:
        for line in proc.stdout:
            print(line,end="",flush=True)
            log.write(line); log.flush()
        status=proc.wait()
if status: raise RuntimeError(f"Run exited with status {status}. See the final messages above.")
if not bundle.is_file(): raise RuntimeError("Result bundle is missing")
print("Completed evidence:",bundle)
try:
    from google.colab import files
except ImportError:
    pass
else:
    files.download(str(bundle))
'''.replace('__DATA__',repr(base64.b64encode(compressed).decode())).replace('__HASH__',repr(hashlib.sha256(compressed).hexdigest()))
compile(code,"pair35_cell","exec")
intro="""# AnharmonicLabs · Live Command-R pair scaling

Run this code cell in a Linux x86-64 CPU session. It uses the pinned 13.82 GB Command-R Q2_K checkpoint and checks its SHA-256. If available, it reuses the prior cell's model cache. A fresh session needs disk for the checkpoint and build.

The native CPU reference sets the prompt and token prefixes. The two simulated tile modes execute the same arithmetic in every query/key rotation across all 40 layers. One mode computes a power-of-two scale per 128-channel head row and the other per channel pair. Compare full next-token score vectors with the native reference and the independent integer controls. The scale timer covers the factor-computation loop, including storing factors, and is measured separately from whole inference time. Timings measure the instrumented host simulator.
"""
cells=[dict(id="pair35-guide",cell_type="markdown",metadata={},source=intro.splitlines(True)),
       dict(id="pair35-live",cell_type="code",metadata={},execution_count=None,outputs=[],source=code.splitlines(True))]
nb={"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"cells":cells}
(root.parent/"ThPU_Live35B_Pair_Scaling.ipynb").write_text(json.dumps(nb,indent=1))
