"""Run the four-tile transport comparison and 3B precision sweep."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback
import zipfile

SRC=Path(__file__).resolve().parent
BASE=Path("/content") if Path("/content").is_dir() else Path.cwd()
CACHE=Path(os.getenv("THPU_NEXT_CACHE",BASE/"thpu_next_cache")).resolve()
WORK=Path(tempfile.mkdtemp(prefix="thpu_next_",dir=BASE))
EVIDENCE=WORK/"evidence";EVIDENCE.mkdir(parents=True)


def run(*args,**kwargs):
    return subprocess.run([str(a) for a in args],check=True,**kwargs)


def file_id(path,expected):
    if len(expected)==40:
        data=path.read_bytes()
        return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(8<<20),b""):h.update(chunk)
    return h.hexdigest()


def verify_sources():
    origin=json.loads((SRC/"ORIGIN.json").read_text())
    for name,expected in origin["git_blob_sha1"].items():
        path=SRC/name
        if not path.is_file() or file_id(path,expected)!=expected:
            raise RuntimeError("Pinned ThPU source mismatch: "+name)
    return origin


def setup_command(stage, *args, env=None):
    print(f"[setup] {stage}", flush=True)
    path = EVIDENCE / "setup.log"
    command = [str(a) for a in args]
    with path.open("a") as log:
        log.write(f"\n[setup] {stage}\n")
        log.flush()
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        tail = "\n".join(path.read_text(errors="replace").splitlines()[-20:])
        raise RuntimeError(f"{stage} exited {result.returncode}.\n{tail}")


def ensure_environment(envdir):
    python = envdir / "bin/python"
    if importlib.util.find_spec("pip") is not None:
        host_pip = [sys.executable, "-m", "pip"]
    else:
        host = shutil.which("python3")
        if host and subprocess.run([host, "-m", "pip", "--version"], stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL).returncode == 0:
            host_pip = [host, "-m", "pip"]
        else:
            pip = shutil.which("pip3") or shutil.which("pip")
            host_pip = [pip] if pip else []
    if not (python.is_file() and (envdir / "pyvenv.cfg").is_file()):
        # Debian/Colab may provide venv without the optional ensurepip module.
        if importlib.util.find_spec("venv") is not None:
            setup_command("Create isolated Python", sys.executable, "-m", "venv",
                          "--without-pip", envdir)
        else:
            if not host_pip:
                raise RuntimeError("Python has no venv module and no pip command to install virtualenv.")
            helper = envdir.parent / "virtualenv_tools"
            setup_command("Fetch isolated environment builder", *host_pip,
                          "install", "--target", helper, "virtualenv==20.31.2")
            setup_command("Create isolated Python", sys.executable, "-m", "virtualenv", envdir,
                          env={**os.environ, "PYTHONPATH": str(helper)})
    if subprocess.run([python, "-I", "-m", "pip", "--version"],
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        # Repair a partial environment from an earlier run as well as a new one.
        if importlib.util.find_spec("ensurepip") is not None and subprocess.run(
                [python, "-I", "-m", "ensurepip", "--upgrade"], stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL).returncode == 0:
            return python
        if not host_pip:
            raise RuntimeError("The isolated Python lacks pip and ensurepip, and no host pip3 command was found.")
        setup_command("Install pip inside the isolated Python", *host_pip,
                      "--python", python, "install", "pip>=23")
    return python


def environment():
    CACHE.mkdir(parents=True,exist_ok=True)
    envdir=CACHE/("cpu_env_"+platform.python_version())
    python=ensure_environment(envdir)
    setup_command("Prepare CPU PyTorch", python,"-I","-m","pip","install","--disable-pip-version-check",
                  "--index-url","https://download.pytorch.org/whl/cpu","torch==2.6.0+cpu")
    setup_command("Prepare model and RTL dependencies",python,"-I","-m","pip","install",
                  "--disable-pip-version-check","transformers==4.51.3","accelerate==1.6.0",
                  "verilator==5.38.0","numpy>=1.26,<3")
    toolroot=Path(subprocess.check_output([python,"-c","import pathlib,verilator;print(pathlib.Path(verilator.__file__).parent)"],text=True).strip())
    env={**os.environ,"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"4","OPENBLAS_NUM_THREADS":"1",
         "VERILATOR_ROOT":str(toolroot),"PATH":str(toolroot/"bin")+os.pathsep+str(envdir/"bin")+os.pathsep+os.environ["PATH"],
         "PYTHONPATH":str(SRC)+os.pathsep+str(SRC/"hardware/topogpu")}
    for name in ("g++","make","curl","perl"):
        if not shutil.which(name,path=env["PATH"]):raise RuntimeError("Missing build prerequisite: "+name)
    return python,env


def acquire_model(env):
    supplied=os.getenv("MODEL_DIRECTORY","").strip()
    model=Path(supplied).expanduser().resolve() if supplied else CACHE/"qwen2.5-coder-3b"
    model.mkdir(parents=True,exist_ok=True)
    revision="488639f1ff808d1d3d0ba301aef8c11461451ec5"
    digests={
        "config.json":"d788c54a94283391b471576fac337f4d298d7f7e","generation_config.json":"c28f9c697cbc09f047434efec57556505af31111",
        "merges.txt":"20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0","model.safetensors.index.json":"f19a6485b4ed2c95c2e34021106b8a80ea1cdaf9",
        "tokenizer.json":"443909a61d429dff23010e5bddd28ff530edda00","tokenizer_config.json":"acee076f49bf3c0298e15de0909d1da7b392f0c3",
        "vocab.json":"4783fe10ac3adce15ac8f358ef5462739852c569","LICENSE":"ed317377ac0abff39f17eec693ce664f4b8152af",
        "model-00001-of-00002.safetensors":"5b684409377e037e5ed75d680a070126e841dab17e8cb9a818868deadf01ab39",
        "model-00002-of-00002.safetensors":"8bc5227aae6174eaf0b589fd4fbeb0de046a1fc951a67f2d2538acad811e1068"}
    for name,expected in digests.items():
        final=model/name
        if final.is_file():
            if file_id(final,expected)!=expected:raise ValueError("Existing pinned model file differs: "+str(final))
            continue
        if supplied:raise FileNotFoundError(final)
        part=model/(name+".part")
        print("Downloading",name,flush=True)
        run("curl","-fsSL","--retry","4","-C","-","-o",part,
            f"https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct/resolve/{revision}/{name}",env=env)
        if file_id(part,expected)!=expected:raise ValueError("Download checksum failed: "+str(part))
        part.replace(final)
    (EVIDENCE/"model_manifest.json").write_text(json.dumps({"revision":revision,"hashes":digests},indent=2))
    return model


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


def child(python,env,model):
    code='''
import json,sys
from pathlib import Path
from device import QmulQueue
from precision import run_precision
q=QmulQueue()
try:
 r=run_precision(Path(sys.argv[1]),q,Path(sys.argv[2]),steps=2)
 print(json.dumps({"aggregate":r["aggregate"],"recommended_for_35b":r["recommended_for_35b"]},indent=2))
finally:q.close()
'''
    run(python,"-u","-c",code,model,EVIDENCE/"precision",env=env)


def package(target):
    target.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
        for root,label in ((EVIDENCE,"evidence"),(SRC,"src")):
            for path in sorted(root.rglob("*")):
                if path.is_file() and not {"__pycache__","obj","build"}.intersection(path.relative_to(root).parts):
                    archive.write(path,str(Path(label)/path.relative_to(root)))


def main():
    if sys.platform!="linux" or platform.machine()!="x86_64":raise RuntimeError("Use an x86-64 Linux Colab CPU runtime")
    report={"status":"running","work":str(WORK),"stage":"verify source"}
    target=Path(os.getenv("THPU_BUNDLE_PATH",WORK/"ThPU_next_evidence.zip")).resolve()
    try:
        print("Python",platform.python_version(),"| work directory",WORK,flush=True)
        origin=verify_sources()
        report["stage"]="set up Python dependencies"
        python,env=environment()
        report["stage"]="four-tile RTL comparison"
        fabric=module(SRC/"fabric/run_compare.py","fabric_compare").run_compare(
            SRC/"hardware/topogpu/rtl",EVIDENCE/"fabric",env)
        print("TOPOLOGY OUTPUT PARITY: PASS")
        print("DIRECT / SHARED CYCLES:",fabric["direct"]["cycles_per_2x2_image"],"/",fabric["shared"]["cycles_per_2x2_image"])
        print("DIRECT CYCLE REDUCTION (%):",fabric["direct_cycle_reduction_percent"])
        report["stage"]="verify or download the 3B checkpoint"
        model=acquire_model(env)
        report["stage"]="3B precision sweep"
        child(python,env,model)
        precision=json.loads((EVIDENCE/"precision/precision_report.json").read_text())
        report={"status":"completed","rtl_commit":origin["commit"],"topology":fabric,
                "precision_aggregate":precision["aggregate"],"recommended_for_35b":precision["recommended_for_35b"],
                "scope":"64 2x2 stencil inputs and five prompts with two score positions each"}
        current=precision["aggregate"]["q15"];best=precision["aggregate"][precision["recommended_for_35b"]]
        report["best_mean_error_reduction_percent"]=100*(current["mean_relative_l2"]-best["mean_relative_l2"])/current["mean_relative_l2"]
        report["best_max_error_reduction_percent"]=100*(current["max_relative_l2"]-best["max_relative_l2"])/current["max_relative_l2"]
        print("3B BEST CANDIDATE:",report["recommended_for_35b"])
        print("3B MEAN / MAX ERROR REDUCTION (%):",report["best_mean_error_reduction_percent"],"/",report["best_max_error_reduction_percent"])
    except BaseException:
        report["status"]="incomplete";report["error"]=traceback.format_exc();raise
    finally:
        (EVIDENCE/"summary.json").write_text(json.dumps(report,indent=2))
        package(target);print("Evidence ZIP:",target,flush=True)


if __name__=="__main__":main()
