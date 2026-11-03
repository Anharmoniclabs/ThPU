"""Assemble a single Colab cell from the validated archives and experiment source."""
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent
workspace = root.parent
def pack(entries):
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,"w") as archive:
        for name,data in sorted(entries.items()):
            archive.writestr(zipfile.ZipInfo(name,date_time=(2026,11,3,0,0,0)),data,
                             compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    return buffer.getvalue()

topology = workspace/"upload/evidence (4).zip"
trace = workspace/"upload/evidence.zip"
assert hashlib.sha256(topology.read_bytes()).hexdigest()=="4f9fb3dbff7ad9d1de1e7f7bd88fa33727d0597e59a35af07ec09a81094f8a0a"
assert hashlib.sha256(trace.read_bytes()).hexdigest()=="60b8f4eaf6fce57fe01b651adcd36f485f2d0e3352620f912b0eb8fe937a00e4"
with zipfile.ZipFile(topology) as z:
    origin=json.loads(z.read("src/ORIGIN.json"))
    entries={"src/ORIGIN.json":z.read("src/ORIGIN.json")}
    for name,git_id in origin["git_blob_sha1"].items():
        raw=z.read("src/"+name)
        assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==git_id
        entries["src/"+name]=raw
    for name in z.namelist():
        if name.startswith("src/fabric/") and name.endswith((".sv",".cpp",".py")): entries[name]=z.read(name)
with zipfile.ZipFile(trace) as z:
    rows={n:z.read(n) for n in z.namelist() if n.startswith("A/") and n.endswith(".f32")}
    assert len(rows)==148
    rows["report.json"]=z.read("report.json")
entries["native_trace.zip"]=pack(rows)
entries["rotary.py"]=(root/"rotary.py").read_bytes()
for p in (root/"mesh").iterdir():
    if p.is_file() and p.suffix in (".py",".cpp",".sv"): entries["mesh/"+p.name]=p.read_bytes()
assert "mesh/test_mesh.py" in entries
data=pack(entries)
cell=(root/"cell_template.py").read_text().replace("__PAYLOAD__",base64.b64encode(data).decode()).replace(
    "__EXPECTED__",hashlib.sha256(data).hexdigest())
compile(cell,"thpu_cell","exec")
intro="""# ThPU · Matched routing and rotary precision

Run the single code cell in an x86-64 Colab CPU runtime. It includes your saved Command-R trace and pinned tile sources. A fresh runtime may download the simulator. The cell exports a ZIP with the per-case counts, per-row errors and exact experiment inputs.

1. Four tiles filter the same 2×2 input under three exchange schedules. Every schedule uses the same local SRAMs and common input, compute and output phases. Compare exchange cycles separately from total cycles. The shared scratchpad publishes four values and pipelines eight one-port reads. The parallel direct schedule transfers four horizontal packets in one wave and four vertical packets in another.
2. Reuse 74 native query/key rows from the first head in layer zero of Command-R 35B. Select a scaling width on token positions 0–23 and check positions 24–36. The reported error compares rotary outputs on this recorded prompt. Smaller groups use more host scales. Final model logits and physical performance require separate experiments.
"""
nb=dict(nbformat=4,nbformat_minor=5,metadata={"kernelspec":{"display_name":"Python 3","name":"python3","language":"python"},
        "colab":{"name":"ThPU_Matched_Routing_and_RoPE.ipynb","provenance":[]}},cells=[
        dict(id="guide",cell_type="markdown",metadata={},source=intro.splitlines(True)),
        dict(id="matched-run",cell_type="code",metadata={},execution_count=None,outputs=[],source=cell.splitlines(True))])
path=workspace/"ThPU_Matched_Routing_and_RoPE.ipynb"
path.write_text(json.dumps(nb,indent=1))
print(path,path.stat().st_size)
