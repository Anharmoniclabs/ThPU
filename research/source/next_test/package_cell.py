from pathlib import Path
import base64,hashlib,io,textwrap,zipfile

root=Path(__file__).resolve().parent
source=root/"src"
target=root.parent/"ThPU_Topology_and_3B_Precision_Cell.py"
files=[p for p in sorted(source.rglob("*")) if p.is_file() and not {"__pycache__","build"}.intersection(p.relative_to(source).parts) and p.suffix not in (".pyc",".so",".o")]
buffer=io.BytesIO()
with zipfile.ZipFile(buffer,"w") as archive:
    for path in files:
        info=zipfile.ZipInfo(path.relative_to(source).as_posix(),date_time=(2026,11,3,0,0,0))
        archive.writestr(info,path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
raw=buffer.getvalue();digest=hashlib.sha256(raw).hexdigest()
chunks=textwrap.wrap(base64.b64encode(raw).decode(),100,break_on_hyphens=False)
prefix='''#@title AnharmonicLabs · four-tile topology + 3B precision test
# Paste this entire file into one Google Colab CPU cell and run it.
# Optional existing full Transformers snapshot. GGUF is a different format.
MODEL_DIRECTORY = "" #@param {type:"string"}
DOWNLOAD_EVIDENCE = True #@param {type:"boolean"}

import base64,hashlib,io,os
from pathlib import Path
import subprocess,sys,tempfile,zipfile

PAYLOAD = (\n'''
suffix=f''')
payload=base64.b64decode(PAYLOAD,validate=True)
if hashlib.sha256(payload).hexdigest()!={digest!r}:
    raise RuntimeError("The pasted source cell is incomplete. Copy it again.")
base=Path("/content") if Path("/content").is_dir() else Path.cwd()
source=base/"thpu_topology_precision_sources"/{digest[:16]!r}
source.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for name in archive.namelist():
        path=source/name
        if not path.resolve().is_relative_to(source.resolve()):raise RuntimeError("Invalid embedded path")
        path.parent.mkdir(parents=True,exist_ok=True);data=archive.read(name)
        if not path.is_file() or path.read_bytes()!=data:path.write_bytes(data)
env=os.environ.copy()
if MODEL_DIRECTORY.strip():env["MODEL_DIRECTORY"]=MODEL_DIRECTORY.strip()
export=Path(tempfile.mkdtemp(prefix="thpu_next_result_",dir=base))/"evidence.zip"
env["THPU_BUNDLE_PATH"]=str(export)
log_path=export.parent/"runner.log"
print("Run log:",log_path,flush=True)
with log_path.open("w",encoding="utf-8") as log:
    with subprocess.Popen([sys.executable,"-u",str(source/"runner.py")],env=env,
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace") as proc:
        for line in proc.stdout:
            log.write(line); log.flush()
            print(line,end="",flush=True)
        status=proc.wait()
if export.is_file():
    print("Evidence:",export,flush=True)
if status:
    from collections import deque
    with log_path.open(encoding="utf-8") as log:
        tail="".join(deque(log,maxlen=30))
    raise RuntimeError(f"ThPU run exited with status {{status}}. Last runner messages:\\n{{tail}}")
if DOWNLOAD_EVIDENCE and export.is_file():
    try:from google.colab import files
    except ImportError:pass
    else:files.download(str(export))
'''
body=prefix+"\n".join("    "+repr(chunk) for chunk in chunks)+"\n"+suffix
compile(body,str(target),"exec");target.write_text(body)
print(target,len(body.encode()),hashlib.sha256(body.encode()).hexdigest())
