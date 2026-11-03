import io,hashlib,textwrap,zipfile,base64
from pathlib import Path
import nbformat as nb
base=Path(__file__).resolve().parent
b=io.BytesIO()
with zipfile.ZipFile(b,'w',compression=zipfile.ZIP_DEFLATED) as z:
 for name in ['llm_run.py','device_budget.py','ggml_hook/check_trace.py']:
  z.write(base/'actual_journal'/name,name)
 for name in ['phase_probe.py','placement.py','weight_map.py','replay_audit.py','test_repair.py','full_reference.json','archive_report.json']:
  z.write(base/'repair'/name,name)
src=b.getvalue()
n=nb.v4.new_notebook(metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'accelerator':'GPU','colab':{'name':'AnharmonicLabs_ThPU_Failure_Isolation.ipynb','provenance':[]}})
def md(t):n.cells.append(nb.v4.new_markdown_cell(textwrap.dedent(t).strip()))
def code(t,meta=None):n.cells.append(nb.v4.new_code_cell(textwrap.dedent(t).strip(),metadata=meta or {}))
md("""
# AnharmonicLabs · Isolate the two 7B failures

Open this notebook on the **same T4 runtime** as the dispatch journal. It uses the already-built, hash-verified CUDA wheel. **There is no compilation step.** A different or cleared runtime requires a copy of the original wheel. The dispatch result ZIP contains the wheel's digest, not the wheel itself.

The original run verified 3,024 substituted rotations. Its 4,096 MiB run failed before inference on a 4,168.09 MiB device weight allocation. At all fitting budgets the native logits matched one another byte-for-byte; the hook logits also matched themselves across budgets. Yet all 18 hook-versus-native teacher positions failed the original numeric gate. The experiment below changes one factor at a time. Reaching an ordinary hybrid fit is a placement result. It counts as a ThPU benefit only if the matched controls also support that conclusion.
""")
code('''
PRIOR_BASE = "/content/thpu_application_journals"
WHEEL = ""            # Optional exact .whl path, e.g. on mounted Drive
MODEL = ""            # Optional exact Q4_K_M GGUF path; otherwise reuse the HF cache
PRIOR_ZIP = ""        # Optional original ThPU_DISPATCH_...zip to re-audit and get the native logits
OUTPUT_ROOT = "thpu_failure_isolation"
RUN_PHASES = True
RUN_PLACEMENT = True
DOWNLOAD = True
''')
code('''#@title Restore checked scripts and prepare a fresh run
import json, os, sys, io, base64, hashlib, zipfile, tempfile, shutil, subprocess
from pathlib import Path
source=base64.b64decode("".join("""%%B64%%""".split()),validate=True)
if hashlib.sha256(source).hexdigest()!="%%DIG%%":raise ValueError("Source digest mismatch")
ROOT=Path(tempfile.mkdtemp(prefix="thpu_repair_src_")).resolve()
with zipfile.ZipFile(io.BytesIO(source)) as z:
    for s in z.namelist():
        if not (ROOT/s).resolve().is_relative_to(ROOT):raise ValueError(s)
    z.extractall(ROOT)
top=Path(OUTPUT_ROOT).expanduser().resolve();top.mkdir(parents=True,exist_ok=True)
OUT=Path(tempfile.mkdtemp(prefix="ThPU_ISOLATION_",dir=top))
sys.path.insert(0,str(ROOT))
from llm_run import sha256, DEFAULT_SHA
ref=json.loads((ROOT/"full_reference.json").read_text())
env=dict(os.environ,PYTHONPATH=str(ROOT),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
stages={}
def mark(name,value):
    stages[name]=value;(OUT/"status.json").write_text(json.dumps(stages,indent=2));print(name,value,flush=True)
def cmd(name,args):
    log=OUT/(name+".log")
    with log.open("w") as f: p=subprocess.Popen([sys.executable,*map(str,args)],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT,env=env)
    try:
        while p.poll() is None:
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:print(name,"running; see",log.name,flush=True)
    except BaseException:
        p.terminate();p.wait();raise
    if p.returncode:raise RuntimeError(log.read_text(errors="replace")[-1800:])
def run(name,fn):
    mark(name,"running")
    try: value=fn()
    except Exception as e:mark(name,"failed: "+str(e));return None
    mark(name,"completed");return value
print(OUT)
'''.replace('%%B64%%','\n'.join(textwrap.wrap(base64.b64encode(src).decode(),120))).replace('%%DIG%%',hashlib.sha256(src).hexdigest()),{'cellView':'form','jupyter':{'source_hidden':True}})
md("""
## 1. Re-read the evidence

The bundled report was independently computed from the uploaded logit vectors. To repeat the calculation locally, set `PRIOR_ZIP` to that original result archive. This also extracts the hash-checked full-placement native reference for later comparisons.
""")
code('''
historical=json.loads((ROOT/"archive_report.json").read_text())
original_ref=None
if PRIOR_ZIP:
    p=Path(PRIOR_ZIP).expanduser().resolve()
    if sha256(p)!=historical["run_sha256"]:raise RuntimeError("Different run ZIP")
    cmd("re-audit",["replay_audit.py",p,"--out",OUT/"archive_report.json"])
    historical=json.loads((OUT/"archive_report.json").read_text())
    with zipfile.ZipFile(p) as z:
        item=next(s for s in z.namelist() if s.endswith("/0_stock.npy"))
        original_ref=OUT/"original_native.npy";original_ref.write_bytes(z.read(item))
else:
    shutil.copyfile(ROOT/"archive_report.json",OUT/"archive_report.json")
    prior=Path(PRIOR_BASE).expanduser()
    if prior.is_dir():
        for candidate in prior.glob("ThPU_DISPATCH_*/gguf/llm_evidence_*/0_stock.npy"):
            if sha256(candidate)==ref["logit_sha256"]:original_ref=candidate;break
if original_ref is not None and sha256(original_ref)!=ref["logit_sha256"]:raise RuntimeError("Source logit mismatch")
print("Teacher positions passing all numeric checks in original run:",historical["accepted_teacher_positions"],"/",historical["teacher_positions"])
print("Largest centered logit relative error:",historical["max_centered_relative_l2"])
print("Original full-GPU quality reference available:",original_ref is not None)
run("cpu_unit_tests",lambda:cmd("unit-tests",["-m","pytest","-q","test_repair.py"]))
''')
md("""
## 2. Locate the original wheel and checkpoint

Only the exact wheel from the uploaded T4 run is accepted. Installation uses a temporary directory and does not change the system binding. If the cache is gone, point `WHEEL` to a saved copy. If you rebuilt a different wheel, treat that as a different experiment and reestablish the reference.
""")
code('''
def gpu_setup():
    probe=subprocess.run(["nvidia-smi","--query-gpu=name,driver_version","--format=csv,noheader"],capture_output=True,text=True,check=True)
    print(probe.stdout.strip())
    prior=Path(PRIOR_BASE).expanduser()
    candidates=([Path(WHEEL).expanduser()] if WHEEL else list((prior/"build_cache").glob("*/*.whl")))
    wheel=next((w for w in candidates if w.is_file() and sha256(w)==ref["wheel"]["sha256"]),None)
    if wheel is None:raise FileNotFoundError("Original wheel missing. Set WHEEL or point PRIOR_BASE to its cache. No compilation was started.")
    cmd("binding-deps",["-m","pip","install","diskcache","jinja2","typing-extensions"])
    bind=ROOT/"binding";cmd("install",["-m","pip","install","--no-deps","--target",bind,wheel])
    env["PYTHONPATH"]=os.pathsep.join((str(bind),str(ROOT)))
    cmd("binding_probe",["-c","import pathlib,sys,llama_cpp as l; assert pathlib.Path(l.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1])); l.llama_backend_init(); assert l.llama_supports_gpu_offload()",bind])
    if MODEL:model=Path(MODEL).expanduser().resolve()
    else:
        from huggingface_hub import hf_hub_download
        model=Path(hf_hub_download("bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF","DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf"))
    if sha256(model)!=DEFAULT_SHA:raise RuntimeError("Wrong checkpoint digest")
    print("Same wheel, same checkpoint verified.")
    return model
model=run("gpu_setup",gpu_setup) if RUN_PHASES or RUN_PLACEMENT else None
''')
md("""
## 3. Locate the first model-score divergence

Four fresh workers use identical weights and inputs: all-native, host during prompt ingestion only, host during teacher-forced decode only, and host throughout. Each enabled operation must generate a same-tensor native-validation trace; each disabled step must generate zero calls. The first prompt is also tested at every prefix length, with the native arm using the same batching. Numerical limits remain unchanged. This diagnoses the stage of divergence; it cannot identify a particular transformer layer or prove the cause of amplification.
""")
code('''
if model and RUN_PHASES:
    def phases():
        folder=OUT/"phases";cmd("phase-sweep",["phase_probe.py","--model",model,"--out",folder])
        r=json.loads((folder/"phase_report.json").read_text())
        for mode,v in r["variants"].items():print(mode,"first failed prefix:",v["first_failed_prefix"],"failed positions:",v["failed_teacher_positions"])
    run("phase_sweep",phases)
else:mark("phase_sweep","skipped: GPU setup missing or disabled")
''')
md("""
## 4. Change weight placement before allocation

First inventory the actual GGUF tensor directory. Its padded on-disk spans identify the largest tensors and candidate blocks; they do not predict an exact GPU allocator peak. Then test 28/24/20 GPU layers at 4,096 MiB and 12/8/4 at 2,048 MiB. For each budget, stop at the first sampled split where both ordinary controls execute. Each split uses the original physical reservation, matched inputs, native controls, hook, quality gates, telemetry and load-time error checks.

If the original native logit file is available, the report additionally compares each fitting arm against the prior all-GPU model across placements. Without it, only the within-placement quality result is available. A normal llama.cpp CPU/GPU split changes tensor residency; this step does not implement the historical spectral packing or a window that streams weights through GPU memory.
""")
code('''
if model and RUN_PLACEMENT:
    def placement():
        cmd("tensor-directory",["weight_map.py","--model",model,"--out",OUT/"tensor_inventory.json"])
        a=["placement.py","--model",model,"--out",OUT/"placements"]
        if original_ref is not None:a+=["--reference-logits",original_ref]
        cmd("placement-sweep",a)
        r=json.loads((OUT/"placements/placement.json").read_text())
        for row in r["results"]:print(row["budget_mib"],row["gpu_layers"],row["arms"],"full-placement parity:",{k:v['passed'] for k,v in row["relative_to_full_gpu"].items()})
    run("weight_placement",placement)
else:mark("weight_placement","skipped: GPU setup missing or disabled")
''')
md("""
## 5. Engineering decisions and evidence

* If prompt-only fails at the first prediction and decode-only matches there, localize the next intervention to prompt processing. If decode-only diverges after that, the decode path also needs investigation. The next native diagnostic should record the first divergent layer and compare **host-computed/native-returned** vs **host-computed/host-returned** activations.
* When ordinary partial placement fits, use its logit agreement, throughput and host memory as the bar for a real packed/streamed backend. The next implementation target is the largest eligible weight group in the inventory. Allocate a bounded staging buffer at load time, consume packed weights without keeping a full GPU copy, and verify that the measured device peak falls. Measure prefill and decode separately.
* Report host RAM and tokens/s along with GPU bytes. A lower cap is only attributable to your implementation if matched ordinary offload cannot meet the same quality and performance conditions.
""")
code('''
manifest={"stages":stages,"files":{p.relative_to(OUT).as_posix():sha256(p) for p in OUT.rglob("*") if p.is_file() and p!=OUT/"manifest.json"}}
(OUT/"manifest.json").write_text(json.dumps(manifest,indent=2))
result=Path(shutil.make_archive(str(OUT),"zip",root_dir=OUT))
print(result,json.dumps(stages,indent=2))
if DOWNLOAD:
    try:from google.colab import files
    except ImportError:
        from IPython.display import FileLink,display
        display(FileLink(os.path.relpath(result)))
    else:files.download(str(result))
''')
nb.validate(n)
for c in n.cells:
 if c.cell_type=='code':compile(c.source,'<cell>','exec')
nb.write(n,base/'AnharmonicLabs_ThPU_Failure_Isolation.ipynb')
