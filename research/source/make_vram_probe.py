from pathlib import Path
import hashlib, io, zipfile, base64, textwrap
import nbformat as nb
root=Path(__file__).resolve().parent
names=['graph_vram.py','warp_lm_memory.py','gguf_baseline.py','assets/warp.pt','assets/warp_topological_lm.py','assets/check_mixer.py','assets/mixer_parity.json','assets/WARP003_PROVENANCE.md','assets/reference_cpu_warp003.json']
data=io.BytesIO()
with zipfile.ZipFile(data,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for name in names:
        z.write(root/'vram_probe'/name,name)
    for name in ['__init__.py','journal.py']:
        z.write(root/'ThPU/src/thpu_engine'/name,'thpu_engine/'+name)
payload=data.getvalue()
n=nb.v4.new_notebook(metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'colab':{'name':'AnharmonicLabs_ThPU_VRAM_Experiment.ipynb','provenance':[]},'accelerator':'GPU'})
def md(s):n.cells.append(nb.v4.new_markdown_cell(textwrap.dedent(s).strip()))
def code(s,**meta):n.cells.append(nb.v4.new_code_cell(textwrap.dedent(s).strip(),metadata=meta))
md("""
# AnharmonicLabs · How much dedicated GPU memory does the workload need?

Choose **Runtime → Change runtime type → GPU**, then **Run all** in Colab. This notebook runs three distinct experiments. Every comparison fixes the inputs and starts each method in a fresh process.

| Experiment | Question it answers |
|---|---|
| ThPU Green–Gram | How much GPU allocator memory does the implicit graph solve use compared with storing the explicit response matrix? |
| WARP-003, 115,786 parameters | Can the same learned character model evaluate its graph operation with fewer GPU bytes while preserving logits? |
| DeepSeek 7B GGUF | How much GPU memory, system RAM and time does ordinary llama.cpp inference use as layers move between CPU and GPU? |

**The 7B section is a control.** It runs an existing pretrained model with llama.cpp. The ThPU graph solver is not integrated into that model. A future 7B ThPU path must be compared with these controls at identical precision, context, output length and acceptable quality. The first WARP-003 CUDA measurement and all 7B GPU timings must come from the machine that runs this notebook.

By default the last experiment downloads one **4.68 GB** Q4_K_M checkpoint on a GPU runtime and builds a CUDA-enabled Python binding if necessary. Set `RUN_7B = False` for the two smaller experiments. The final cell saves the fresh reports as a ZIP.
""")
code('''
RUN_7B = True
MODEL_GGUF = ""     # Optional path to the same GGUF on an already mounted Drive.
OUTPUT_ROOT = "thpu_vram_runs"
DOWNLOAD_RESULTS = True
PARTIAL_GPU_LAYERS = 8
CONTEXT = 512
OUTPUT_TOKENS = 32
''')
md("## 1. Restore verified source")
b64='\n'.join(textwrap.wrap(base64.b64encode(payload).decode(),120))
code('''#@title Restore the solvers, the WARP-003 checkpoint and the benchmark programs
import base64, io, hashlib, json, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path
from datetime import datetime, timezone
source = base64.b64decode("".join("""%%B64%%""".split()),validate=True)
source_hash = hashlib.sha256(source).hexdigest()
if source_hash != "%%SHA%%":
    raise RuntimeError("Embedded experiment source failed its SHA-256 check")
WORK = Path(tempfile.mkdtemp(prefix="thpu_vram_source_")).resolve()
with zipfile.ZipFile(io.BytesIO(source)) as z:
    for name in z.namelist():
        if not (WORK / name).resolve().is_relative_to(WORK):
            raise ValueError("Invalid source path")
    z.extractall(WORK)
base = Path(OUTPUT_ROOT).expanduser().resolve()
base.mkdir(exist_ok=True, parents=True)
OUT = Path(tempfile.mkdtemp(prefix="ThPU_VRAM_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_", dir=base))
env = dict(os.environ, PYTHONPATH=str(WORK), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
runs = {}
def record(name,status):
    runs[name]=status
    (OUT/"experiment-status.json").write_text(json.dumps(runs,indent=2))
def run(name, arguments, extra_env=None):
    p = subprocess.run([sys.executable, *map(str,arguments)], cwd=WORK, env={**env, **(extra_env or {})},
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (OUT / (name+".log")).write_text(p.stdout)
    record(name,"completed" if p.returncode==0 else "failed")
    if p.returncode: print(p.stdout[-3000:])
    p.check_returncode()
    return p.stdout
print("Verified source:", source_hash)
print("New results folder:", OUT)
'''.replace('%%SHA%%',hashlib.sha256(payload).hexdigest()).replace('%%B64%%',b64),cellView='form',jupyter={'source_hidden':True})
md("## 2. Check the hardware")
code('''
import platform
try:
    import torch
except ImportError:
    torch = None
GPU = torch is not None and torch.cuda.is_available()
runtime={"python":sys.version,"platform":platform.platform(),"torch":str(torch.__version__) if torch else None,
         "cuda_available":GPU, "gpu":torch.cuda.get_device_name(0) if GPU else None,
         "source_sha256":source_hash,"context":CONTEXT,"output_tokens":OUTPUT_TOKENS,
         "partial_gpu_layers":PARTIAL_GPU_LAYERS}
(OUT/"runtime.json").write_text(json.dumps(runtime,indent=2))
print("GPU:",runtime["gpu"] or "unavailable; CUDA measurements will be skipped.")
''')
md("""
## 3. Measure actual CUDA memory for ThPU

Both arms solve the same 16,384-vertex system with 128 defects and four complex right-hand sides. Both must agree with sparse LU below `1e-10`. The two printed peaks cover setup and solve. Allocated bytes measure live PyTorch tensors; reserved bytes include allocator cache. The JSON also contains point-in-time whole-device snapshots. The result applies to this graph operator.
""")
code('''
if GPU:
    run("graph_vram",["graph_vram.py","--out",OUT/"graph_vram.json"])
    graph=json.loads((OUT/"graph_vram.json").read_text())
    for key, value in graph["workers"].items():
        peak=value["setup_plus_solve"]
        print(key, "peak allocated MiB",round(peak["peak_allocated_bytes"]/2**20,3),
              "| peak reserved MiB",round(peak["peak_reserved_bytes"]/2**20,3))
    print("Full comparison:", OUT/"graph_vram.json")
else:
    record("graph_vram","skipped: no CUDA device")
    print("Skipped actual CUDA memory measurement.")
''')
md("""
## 4. Use the same saved WARP-003 weights

The original PyTorch forward pass materializes each group’s graph matrix. The alternate forward pass applies its weighted edge differences directly. Both run on the same deterministic input IDs. The report checks next-token choices and logit differences at every position, and records both variants’ peak memory on CUDA. A negative number of bytes saved means the alternate implementation used more memory. This character model is a separate experiment from the Green–Gram graph solver. The included CPU PyTorch reference report matched 1,536 of 1,536 next-token choices on fixed random token IDs. It contains no GPU memory measurements.
""")
code('''
numpy_text = run("warp_numpy",["assets/check_mixer.py"])
(OUT/"warp_numpy.json").write_text(numpy_text)
if torch is not None:
    run("warp_torch",["warp_lm_memory.py","--device","cuda" if GPU else "cpu","--report",OUT/"warp_torch.json"])
    w = json.loads((OUT/"warp_torch.json").read_text())
    print("WARP-003:", w["status"], "| matching next-token IDs:",w["top1_matches"],"/",w["positions"])
    if GPU:
        print("Peak allocated bytes saved (dense minus edge):",w["allocated_bytes_saved_dense_minus_edge"])
        print("Peak reserved bytes saved (dense minus edge):",w["reserved_bytes_saved_dense_minus_edge"])
else:
    record("warp_torch","skipped: PyTorch unavailable")
    print("CPU NumPy replay complete. PyTorch unavailable.")
''')
md("""
## 5. Establish the ordinary 7B inference baseline on the T4

The default checkpoint is `bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF / DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf`. Its published SHA-256 is checked after download. If you supply a different local 7B-class GGUF, the harness records the SHA-256 actually used. The same bytes are used for each arm.

The three modes use CPU only, eight layers on GPU by default, and all offloadable layers on GPU. Each uses the same short prompt and greedy fixed-length generation. `CONTEXT` is the reserved context capacity. The JSON records actual prompt length. Results include output IDs, time to first token after loading, decode tokens per second, peak host RSS and sampled process GPU memory. Sampling can miss short peaks. The harness verifies actual GPU placement from logs and counters; unavailable telemetry appears as failure. A single prompt cannot establish general model quality.

Checkpoint and binding sources: [GGUF on Hugging Face](https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF/blob/main/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf) · [llama-cpp-python CUDA installation](https://github.com/abetlen/llama-cpp-python#supported-backends)
""")
code('''
def run_gguf():
    if not (RUN_7B and GPU):
        record("gguf_baseline","skipped: setting disabled or CUDA unavailable")
        print("7B CUDA placement comparison skipped.")
        return
    bind_version="0.3.36"
    check_binding = ("import llama_cpp as lc; from importlib.metadata import version; "
                     "assert version('llama-cpp-python')=='"+bind_version+"'; "
                     "lc.llama_backend_init(); assert lc.llama_supports_gpu_offload()")
    dep_env={}
    probe=subprocess.run([sys.executable,"-c",check_binding],cwd=WORK,env=env,
                         stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    if probe.returncode:
        if not shutil.which("nvcc"):
            raise RuntimeError("CUDA binding not installed and nvcc unavailable. Select a Colab GPU runtime with the CUDA toolkit.")
        major,minor=torch.cuda.get_device_capability(0)
        binding=WORK/"cuda_binding"
        dep_env={"PYTHONPATH":os.pathsep.join((str(binding),str(WORK))),
                 "CMAKE_ARGS":f"-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES={major}{minor}",
                 "CMAKE_BUILD_PARALLEL_LEVEL":"2"}
        print("Building llama-cpp-python with CUDA. This can take several minutes.",flush=True)
        run("binding_deps",["-m","pip","install","diskcache>=5.6.1","jinja2>=2.11.3","typing-extensions>=4.5"])
        run("cuda_binding",["-m","pip","install","--no-cache-dir","--no-deps","--no-binary=llama-cpp-python",
                            "--target",binding,"llama-cpp-python=="+bind_version],dep_env)
        run("binding_probe",["-c",check_binding],dep_env)
    if MODEL_GGUF:
        model=Path(MODEL_GGUF).expanduser().resolve()
        if not model.is_file(): raise FileNotFoundError(model)
    else:
        from huggingface_hub import hf_hub_download
        name="DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf"
        print("Fetching",name,"(4.68 GB, reused if already cached).",flush=True)
        model=Path(hf_hub_download("bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF",name))
        sha=hashlib.sha256()
        with model.open("rb") as f:
            for block in iter(lambda:f.read(8<<20),b""): sha.update(block)
        if sha.hexdigest()!="731ece8d06dc7eda6f6572997feb9ee1258db0784827e642909d9b565641937b":
            raise RuntimeError("Downloaded model differs from the published checkpoint digest.")
    print("Measuring CPU, partial and full offload. Each mode loads the checkpoint in a new process.",flush=True)
    run("gguf_baseline",["gguf_baseline.py","--model",model,"--out",OUT/"gguf.json",
                         "--partial-layers",PARTIAL_GPU_LAYERS,"--ctx",CONTEXT,"--tokens",OUTPUT_TOKENS],dep_env)
    result=json.loads((OUT/"gguf.json").read_text())
    for row in result["modes"]:
        print(row["mode"],row["status"],"| sampled GPU MiB:",row.get("pid_vram_sampled_peak_mib"),
              "| host peak MiB:",row.get("process_peak_rss_mib"),
              "| decode tok/s:",round(row.get("decode_tokens_per_s_after_first",0),2),
              "| matches CPU tokens:",row.get("same_greedy_tokens_as_cpu"))
try:
    if RUN_7B and GPU and not MODEL_GGUF:
        run("hub_dependency",["-m","pip","install","huggingface-hub>=0.25"])
    run_gguf()
except Exception as exc:
    record("gguf_baseline","failed: "+str(exc))
    print("7B baseline failed:",exc,". Completed smaller experiments can still be exported.")
''')
md("""
## 6. Export the evidence

An LLM-wide claim needs one more arm: the same 7B checkpoint running with an actual ThPU-backed operation. Compare its peak GPU and host memory, throughput, and quality with ordinary placement at the same budget. Repeating on longer prompts and held-out inputs tests whether a gain persists. This notebook does not label any 7B control as ThPU.
""")
code('''
result_zip=Path(shutil.make_archive(str(OUT),"zip",root_dir=OUT))
print(json.dumps(runs,indent=2))
print("Result ZIP:",result_zip)
if DOWNLOAD_RESULTS:
    try:
        from google.colab import files
    except ImportError:
        from IPython.display import FileLink, display
        display(FileLink(os.path.relpath(result_zip)))
    else:
        files.download(str(result_zip))
''')
nb.validate(n)
for c in n.cells:
    if c.cell_type=='code':compile(c.source,'<cell>','exec')
nb.write(n,root/'AnharmonicLabs_ThPU_VRAM_Experiment.ipynb')
