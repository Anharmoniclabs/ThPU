#@title Matched four-tile routing and saved 35B rotary precision
import base64, hashlib, importlib.util, io, json, os, platform, shutil
import subprocess, sys, tempfile, traceback, zipfile
from pathlib import Path

# The embedded archive contains source and saved layer-zero rows, no model weights.
PAYLOAD = "__PAYLOAD__"
EXPECTED = "__EXPECTED__"

def run_live(command, env, log_path):
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen([str(x) for x in command], env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace") as proc:
            for line in proc.stdout:
                log.write(line)
                print(line, end="", flush=True)
            code = proc.wait()
    if code:
        raise RuntimeError(f"{Path(command[0]).name} exited with status {code}. See {log_path}.")

def toolchain(base, work):
    probe = ("import pathlib,numpy,verilator; from importlib.metadata import version; "
             "assert version('verilator')=='5.38.0'; print(pathlib.Path(verilator.__file__).parent)")
    candidates = sorted((base/"thpu_next_cache").glob("cpu_env_*/bin/python"),
                        key=lambda p:p.stat().st_mtime if p.is_file() else 0, reverse=True)
    candidates.append(Path(sys.executable))
    env = dict(os.environ)
    for exe in candidates:
        if not exe.is_file(): continue
        test = subprocess.run([str(exe), "-c", probe], capture_output=True, text=True)
        if test.returncode == 0:
            toolroot = Path(test.stdout.strip())
            break
    else:
        exe = Path(sys.executable)
        cache = base/"thpu_ablation_tools"
        cache.mkdir(parents=True, exist_ok=True)
        wheel = cache/"verilator-5.38.0-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
        pip = [str(exe), "-m", "pip"] if importlib.util.find_spec("pip") else [shutil.which("pip3") or "pip"]
        if not wheel.exists():
            run_live([*pip,"download","--no-deps","--only-binary=:all:","-d",cache,"verilator==5.38.0"],
                     env,work/"download.log")
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != "905cb9b18f09741cf310de8a9857cc79baee2e8ffe7fa91614b15299f2b2b79f":
            raise ValueError("Verilator wheel verification failed.")
        target = cache/"site"
        run_live([*pip,"install","--disable-pip-version-check","--no-index","--no-deps","--upgrade",
                  "--target",target,wheel], env,work/"install.log")
        if importlib.util.find_spec("numpy") is None:
            run_live([*pip,"install","--only-binary=:all:","--target",target,"numpy>=1.26,<3"],env,work/"numpy.log")
        env["PYTHONPATH"]=str(target)+os.pathsep+env.get("PYTHONPATH","")
        toolroot = Path(subprocess.check_output([str(exe),"-c",probe],text=True,env=env).strip())
    env.update(VERILATOR_ROOT=str(toolroot),PATH=str(toolroot/"bin")+os.pathsep+env["PATH"],
               OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONUNBUFFERED="1")
    for name in ("verilator","g++","make","perl"):
        if not shutil.which(name,path=env["PATH"]): raise RuntimeError("Missing build tool: "+name)
    return exe,env

def experiment():
    base=Path("/content") if Path("/content").is_dir() else Path.cwd()
    work=Path(tempfile.mkdtemp(prefix="thpu_matched_",dir=base))
    evidence=work/"evidence"
    evidence.mkdir()
    bundle=work/"ThPU_matched_evidence.zip"
    print("Run directory:",work,flush=True)
    summary={"status":"running","stage":"unpack sources","python":sys.version,"host":platform.platform()}
    raw=base64.b64decode(PAYLOAD)
    if hashlib.sha256(raw).hexdigest()!=EXPECTED: raise ValueError("Cell contents are incomplete.")
    try:
        if sys.platform!="linux" or platform.machine()!="x86_64": raise RuntimeError("Use a Colab x86-64 CPU runtime.")
        with zipfile.ZipFile(io.BytesIO(raw)) as package:
            package.extractall(work)
        summary["stage"]="prepare simulator"
        exe,env=toolchain(base,work)
        summary["verilator"]=subprocess.check_output(["verilator","--version"],text=True,env=env).strip()
        print(summary["verilator"],flush=True)
        summary["stage"]="matched four-tile routes"
        print("1/2: measuring the three halo schedules on four tiles",flush=True)
        run_live([exe,work/"mesh/test_mesh.py","--source",work/"src","--out",evidence/"mesh"],env,work/"mesh.log")
        summary["stage"]="rotary precision"
        print("2/2: replaying saved Command-R query/key rows",flush=True)
        run_live([exe,work/"rotary.py",work/"src",work/"native_trace.zip",evidence/"rotary"],env,work/"rotary.log")
        mesh=json.loads((evidence/"mesh/mesh_summary.json").read_text())
        rope=json.loads((evidence/"rotary/report.json").read_text())
        candidate=str(rope["selected_width"])
        baseline=rope["summary"]["128"]["heldout"]["pooled_relative_l2"]
        selected=rope["summary"][candidate]["heldout"]["pooled_relative_l2"]
        summary.update(mesh_pixels_per_mode=mesh["pixels_per_mode"],
                       overlap_vs_shared_cycle_reduction_pct=mesh["overlap_vs_shared_cycle_reduction_pct"],
                       selected_rotary_width=int(candidate), heldout_baseline_pct=100*baseline,
                       heldout_selected_pct=100*selected,rotary_local_pass=rope["local_gate_pass"])
        print(f"ROUTING: overlapping direct used {mesh['overlap_vs_shared_cycle_reduction_pct']:.2f}% fewer total cycles than single-port shared memory.")
        print(f"HELD-OUT ROTARY ROWS: {100*baseline:.6f}% -> {100*selected:.6f}% pooled error (width {candidate}).")
        summary.update(status="completed",stage="done")
    except BaseException:
        summary.update(status="incomplete",error=traceback.format_exc())
        raise
    finally:
        (evidence/"summary.json").write_text(json.dumps(summary,indent=2))
        with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            z.writestr("experiment_inputs.zip",raw)
            for p in sorted(evidence.rglob("*")):
                if p.is_file() and p.suffix in (".json",".csv",".tsv",".npy",".log",".txt",".npz"):
                    z.write(p,p.relative_to(work))
            for p in work.glob("*.log"): z.write(p,p.name)
        print("Evidence:",bundle,flush=True)
    try:
        from google.colab import files
    except ImportError:
        pass
    else:
        files.download(str(bundle))

experiment()
