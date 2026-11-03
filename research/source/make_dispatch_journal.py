"""Package the checked application-backend source into one portable Jupyter notebook."""
from pathlib import Path
import sys, zipfile, io, textwrap, hashlib, base64, json
import nbformat as nf
base=Path(__file__).resolve().parent
project=base/'actual_journal'
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for f in sorted(project.rglob('*')):
        parts=f.relative_to(project).parts
        if not f.is_file() or any(q in {'.pytest_cache','__pycache__','results','test_artifacts'} for q in parts): continue
        if f.suffix in {'.so','.whl','.pyc','.o'}: continue
        z.write(f,f.relative_to(project).as_posix())
    for name in ['__init__.py','journal.py']:
        z.write(base/'ThPU/src/thpu_engine'/name,'thpu_engine/'+name)
    snapshots={'graphics.json':Path('/tmp/thpu-journal-graphic-qa/graphics.json'),
               'stock_encoder_cpu.json':project/'attention/results/stock_encoder_cpu.json',
               'graph_denoiser.json':project/'cap/results/results.json'}
    for key,path in snapshots.items(): z.write(path,'reference/'+key)
    for p in sorted((project/'attention/results').glob('*tiny*.json')): z.write(p,'reference/'+p.name)
source=buf.getvalue()
encoded='\n'.join(textwrap.wrap(base64.b64encode(source).decode(),120))
digest=hashlib.sha256(source).hexdigest()
n=nf.v4.new_notebook(metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'accelerator':'GPU','colab':{'name':'AnharmonicLabs_ThPU_Application_Dispatch_Journal.ipynb','provenance':[]}})
def md(v):n.cells.append(nf.v4.new_markdown_cell(textwrap.dedent(v).strip()))
def code(v,**kw):n.cells.append(nf.v4.new_code_cell(textwrap.dedent(v).strip(),metadata=kw))
md("""
# AnharmonicLabs · ThPU application dispatch under a memory limit

**Run on a Colab T4.** Choose **Runtime → Change runtime type → T4 GPU**, then **Run all**. This journal tests whether an application submitted an operation, the ThPU runtime executed it, the output matched an independent reference, and the control exceeded the same enforceable memory limit. It reports each condition separately.

| Application | Operation under test | Limit |
|---|---|---|
| **Stock FFmpeg** | Its hardware filter discovers a process-local OpenCL platform and enqueues a 64 × 64 periodic-grid image filter. The platform transparently executes a compiled CPU Green solver. | Linux hard process address-space cap |
| Stock SciPy denoising client | SciPy CG calls the Green–Gram preconditioner. Compare explicit storage and ordinary Jacobi. | Linux hard process address-space cap |
| Stock PyTorch encoder | A runtime intercepts causal attention and evaluates it in tiles. Compare native math, native auto, and forced fused. | OS address space on CPU; PyTorch allocator limit on CUDA |
| **DeepSeek 7B, exact Q4_K_M GGUF** | The same patched llama.cpp binary runs optimized native, matched native-off, ThPU-on, and native-vs-ThPU tensor validation. Eligible CUDA Q/K rotary operations execute on the CPU and return their outputs to the CUDA stream. | A separate CUDA process allocates and holds physical VRAM throughout the paired runs |

In the included host reference run, stock FFmpeg produced all 8,192 expected pixels under a 464 MiB address-space cap. The explicit response table could not allocate 128 MiB under that cap. Both the ThPU Fourier implementation and conventional streamed convolution passed. Your run computes its own cap from a prespecified startup calibration.

The FFmpeg platform is an experimental CPU device implementing **one recognized OpenCL program**. The 7B hook replaces the split-half rotary operation on supported tensors; the model weights retain the upstream placement. The tests may find no memory saving or a slower result. The optional final experiment separately tests substituted attention through a stock Hugging Face model.

The checkpoint download is **4.68 GB** unless supplied or cached. Compiling the patched CUDA wheel can take several minutes or longer. Its hash is cached for compatible reruns. Results are written stage by stage, and the final cell downloads a ZIP. A CPU-only run executes the host paths and explicitly skips GPU work.
""")
md("## 1. Run settings")
code('''
RUN_GGUF = True                      # Primary T4 experiment
LOCAL_GGUF = ""                      # Optional path to the pinned GGUF (e.g. on an already-mounted Drive)
GGUF_BUDGETS_MIB = [0, 8192, 5120, 4864, 4096, 2048] # 0 = native capacity. Positive values are physical ceilings.
GGUF_GPU_LAYERS = -1                  # All offloadable layers in BOTH arms
RUN_HOST_DENOISER = True
RUN_STOCK_ENCODER = True
RUN_EXTRA_HF_7B = False               # Separate optional ~15 GB checkpoint download before 4-bit loading
OUTPUT_ROOT = "thpu_application_journals"  # Set to a mounted Drive directory for persistence
DOWNLOAD_ZIP = True
''')
md("""
## 2. Restore the implementation

This file embeds the OpenCL adapter, kernel, application runners, pinned llama.cpp patch, verification tools and previously measured host reference reports. The runtime only reads bundled reference files for comparison. It writes fresh logs to a new output directory.
""")
code('''#@title Restore and verify all embedded source files
import os, sys, json, io, base64, hashlib, zipfile, tempfile, shutil
from pathlib import Path
from datetime import datetime, timezone
payload=base64.b64decode("".join("""%%DATA%%""".split()),validate=True)
SOURCE_SHA=hashlib.sha256(payload).hexdigest()
if SOURCE_SHA!="%%HASH%%":raise RuntimeError("Embedded source SHA-256 mismatch")
ROOT=Path(tempfile.mkdtemp(prefix="thpu_dispatch_src_")).resolve()
with zipfile.ZipFile(io.BytesIO(payload)) as z:
    for name in z.namelist():
        if not (ROOT/name).resolve().is_relative_to(ROOT):raise ValueError(name)
    z.extractall(ROOT)
base=Path(OUTPUT_ROOT).expanduser().resolve()
base.mkdir(parents=True,exist_ok=True)
OUT=Path(tempfile.mkdtemp(prefix="ThPU_DISPATCH_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_"),dir=base))
sys.path.insert(0,str(ROOT))
from session_tools import Run, sha
session=Run(ROOT,OUT,SOURCE_SHA)
print("Verified source:",SOURCE_SHA)
print("Fresh evidence:",OUT)
'''.replace('%%DATA%%',encoded).replace('%%HASH%%',digest),cellView='form',jupyter={'source_hidden':True})
md("## 3. Record the environment and validate the native code")
code('''
import platform, subprocess
def load(path): return json.loads(Path(path).read_text())
def prereqs():
    return session.command("dependencies",[sys.executable,"-m","pip","--disable-pip-version-check","install",
                                           "numpy>=1.24","scipy>=1.12","pytest>=7","threadpoolctl>=3"])
session.stage("python_packages",prereqs)
probe = """import json, importlib.util
if importlib.util.find_spec('torch'):
 import torch
 ok=torch.cuda.is_available()
 print(json.dumps(dict(torch=str(torch.__version__),gpu=(torch.cuda.get_device_name(0) if ok else None),
    arch=(''.join(map(str,torch.cuda.get_device_capability(0))) if ok else None),cuda=torch.version.cuda)))
else: print(json.dumps(dict(torch=None,gpu=None,arch=None,cuda=None)))
"""
hardware=load(session.command("torch_probe",[sys.executable,"-c",probe]))
hardware.update(python=sys.version,platform=platform.platform(),source_sha256=SOURCE_SHA)
(OUT/"runtime.json").write_text(json.dumps(hardware,indent=2))
print("Runtime:",hardware)
def unit_checks():
    targets=["test_llm_run.py"]
    if hardware["torch"]: targets.append("attention/test_runtime.py")
    log=session.command("unit_checks",[sys.executable,"-m","pytest","-q",*targets])
    print(log.read_text()[-700:])
session.stage("harness_unit_tests",unit_checks)
def host_rope():
    session.command("compiled_rope", [sys.executable,"ggml_hook/test_host.py","--json",OUT/"compiled_rope.json"])
    r=load(OUT/"compiled_rope.json");print("Compiled pair rotations vs FP64 oracle:",len(r["cases"]),"cases, max relative L2",r["max_relative_l2"])
session.stage("compiled_host_operation",host_rope)
''')
md("""
## 4. Dispatch from an unchanged FFmpeg executable

The stock hardware-filter command uploads two grayscale frames, requests the specific OpenCL kernel, and downloads the results. No vendor is installed globally. Fresh trials include a roomy limit, a tight limit, an empty vendor directory, and a changed program that the adapter must reject. The script hashes the FFmpeg binary, input, accepted kernel, and output. The scalar Fourier path and dense/streamed convolution apply the same inverse.

Required on Linux: `ffmpeg` built with `program_opencl`, `cc`, a system OpenCL ICD loader, and `libfftw3.so.3`. If a runtime lacks these, the stage reports its error; the 7B section runs independently.
""")
code('''
def graphics():
    folder=OUT/"ffmpeg"
    session.command("stock_ffmpeg",[sys.executable,"graphics/run_graphics.py","--out",folder])
    r=load(folder/"graphics.json")
    assert r["passed"]
    print("Actual OpenCL calls and checked pixels:",2,r["pixels"])
    print("RLIMIT_AS (MiB):",r["tight_rlimit_as_mib"])
    for k,v in r["checks"].items(): print(k,v)
session.stage("stock_ffmpeg_dispatch",graphics)
''')
md("""
## 5. Check the memory controls

The denoising client tests the original implicit Green–Gram path with a true address-space cap in effect before process startup. For the stock encoder, fixed tensors and outputs are compared in fresh workers. A `capacity_against_math` pass and a `capacity_against_native_auto` pass answer different questions. The CUDA encoder cap constrains PyTorch allocations; the GGUF experiment below independently constrains physical device capacity.
""")
code('''
if RUN_HOST_DENOISER:
    def denoiser():
        folder=OUT/"denoising"; session.command("scipy_cg",[sys.executable,"cap/run.py","--out",folder])
        r=load(folder/"results.json")
        print("Independent reference + cap checks:",r["verified"],"| limits (MiB):",r["limits_MiB"])
        if not r["verified"]:raise RuntimeError("Denoising controls failed.")
    session.stage("scipy_green_gram",denoiser)
else:session.status("scipy_green_gram","skipped","disabled")
if RUN_STOCK_ENCODER and hardware["torch"]:
    for device in (["cpu","cuda"] if hardware["gpu"] else ["cpu"]):
        def encoder():
            folder=OUT/"encoder"
            session.command("encoder_"+device,[sys.executable,"attention/application.py","--device",device,"--out",folder])
            r=load(folder/f"stock_encoder_{device}.json")
            if "capacity_against_math" not in r:
                raise RuntimeError("Encoder did not complete. Inspect its report.")
            for label in ["capacity_against_math","capacity_against_native_auto","native_auto_matches_roomy_reference"]:
                print(device,label,r[label])
        session.stage("stock_encoder_"+device,encoder)
else:session.status("stock_encoder","skipped","disabled or PyTorch unavailable")
''')
md("""
## 6. Build the native 7B runtime

The build verifies the published `llama-cpp-python==0.3.36` source archive and the original CUDA `rope.cu` digest before patching it. All arms use the **same binary**. The matched native and substituted arms disable CUDA graphs and fusion. A separate ordinary native arm enables the usual optimizations. The timed hook records work only after the transformed activation is copied back. A third arm compares against native CUDA at each supported call. Compiled wheels are keyed by source hash, Python ABI, CUDA architecture and toolkit version. Partial builds are never reused.

This is a narrow software backend integrated into llama.cpp. The positional-rotation operation uses paired dimensions of Q and K. It is distinct from the periodic Green–Gram solver. Even if the CPU path returns valid activations, the model may need the same VRAM as before.
""")
code('''
binding_env=None
if not RUN_GGUF or not hardware["gpu"]:
    session.status("patched_binding","skipped","no CUDA device or 7B disabled")
else:
    binding_env=session.stage("patched_binding",lambda:session.setup_cuda(
        base/"build_cache",hardware["arch"]))
''')
md("""
## 7. Run the actual 7B fourth arm under physical memory ceilings

The default is the hash-verified DeepSeek-R1-Distill-Qwen-7B Q4_K_M checkpoint (`731ece8d…641937b`). For each positive budget, a separate process reserves and touches physical device memory before either arm starts. It keeps the allocation alive until both finish. A failed reservation, missing trace, incorrect tensor, changed placement or incomplete telemetry cannot count as proof.

The report separates successful execution, capacity, speed and output quality. It includes the number of actual substitutions, trace PIDs, transfer bytes, GPU/host memory, teacher-forced logit differences, greedy output agreement and throughput. An OOM in both arms, or successful execution in both, is a valid result. A unique 7B capacity crossing requires **both native controls** to fail a device allocation at the same cap and the traced substitute to finish, pass the logit and loss tolerances, and preserve greedy sequences and teacher-forced top choices on the tested prompts. The report also records a win over only one control, separately.
""")
code('''
def gguf_trial():
    if not LOCAL_GGUF:
        session.command("hub_dependency",[sys.executable,"-m","pip","install","huggingface-hub>=0.25"])
    checkpoint=session.checkpoint(LOCAL_GGUF)
    rfile=OUT/"gguf/llm.json"; rfile.parent.mkdir(exist_ok=True)
    session.command("same_7b", [sys.executable,"llm_run.py","--model",checkpoint,"--out",rfile,
                    "--budgets-mib",*GGUF_BUDGETS_MIB,"--layers",GGUF_GPU_LAYERS],binding_env)
    r=load(rfile)
    print("Paired status:",r["status"],"| verified capacity crossing:",r.get("crossing_detected"))
    for group in r["budgets"]:
        print("Budget MiB:",group.get("budget_mib"),"| status:",group.get("status"),
              "| crossing vs matched:",group.get("crossing_vs_stock"),
              "| vs optimized native:",group.get("crossing_vs_native_optimized"))
if binding_env is not None:
    session.stage("same_7b_checkpoint",gguf_trial)
else:
    session.status("same_7b_checkpoint","skipped" if not RUN_GGUF or not hardware["gpu"] else "blocked",
                   "requires verified patched CUDA binding")
''')
md("""
## 8. Optional separate 7B attention experiment

Enable `RUN_EXTRA_HF_7B` only if you want the additional Transformers run. It downloads another checkpoint from an immutable model revision (roughly 15 GB before local NF4 quantization) and needs Transformers, bitsandbytes, and Accelerate. The GGUF result and this NF4 result are separate comparisons. Within this experiment the checkpoint, quantization, input IDs, and device placement are matched. The report requires actual captured attention calls from the stock model. An ordinary optimized attention implementation is included as a comparator.
""")
code('''
if RUN_EXTRA_HF_7B and hardware["gpu"]:
    def hf_trial():
        # Isolate the pinned Transformers version and its dependencies from the patched binding.
        from pathlib import Path
        target=Path(tempfile.mkdtemp(prefix="thpu_transformers_"))
        pkgenv={"PYTHONPATH":os.pathsep.join((str(target),str(ROOT)))}
        session.command("hf_packages",[sys.executable,"-m","pip","install","--no-deps","--target",target,
                          "transformers==4.57.6","accelerate","bitsandbytes","tokenizers>=0.22,<0.23",
                          "huggingface-hub>=0.34,<1"])
        session.command("hf_misc_packages",[sys.executable,"-m","pip","install","safetensors","sentencepiece","regex","psutil","pyyaml"])
        p=OUT/"hf_attention.json"
        session.command("hf_attention",[sys.executable,"attention/hf_app.py","--out",p,
                        "--budgets-mib",0,8192,4096],pkgenv)
        r=load(p);print("HF native-capacity quality gate:",r.get("verified"))
    session.stage("optional_hf_7b",hf_trial)
else:session.status("optional_hf_7b","skipped","disabled or CUDA unavailable")
''')
md("""
## 9. Export the journal

The output ZIP contains only fresh measurements, their commands, logs, file hashes and the stage status. Previously measured CPU results are available in the embedded `reference` directory and are never substituted for new ones. Upload **`ThPU_DISPATCH_…zip`** to review the run.

A successful FFmpeg dispatch establishes one stock application and one supported operation. A positive 7B capacity result establishes a claim for that checkpoint and workload. The notebook keeps a successful dispatch separate from a reduction in dedicated VRAM.
""")
code('''
manifest={"source_sha256":SOURCE_SHA,"stages":session.outcomes,"files":{}}
for p in sorted(OUT.rglob("*")):
    if p.is_file() and p!=OUT/"manifest.json":
        manifest["files"][p.relative_to(OUT).as_posix()]=sha(p)
(OUT/"manifest.json").write_text(json.dumps(manifest,indent=2))
result_zip=Path(shutil.make_archive(str(OUT),"zip",root_dir=OUT))
print(json.dumps(session.outcomes,indent=2))
print("Results:",result_zip)
if DOWNLOAD_ZIP:
    try:from google.colab import files
    except ImportError:
        from IPython.display import FileLink, display
        display(FileLink(os.path.relpath(result_zip)))
    else:files.download(str(result_zip))
''')
nf.validate(n)
for c in n.cells:
    if c.cell_type=='code': compile(c.source,'<cell>','exec')
p=base/'AnharmonicLabs_ThPU_Application_Dispatch_Journal.ipynb';nf.write(n,p)
print(f"{len(n.cells)} cells, {p.stat().st_size} bytes; source {digest}")
