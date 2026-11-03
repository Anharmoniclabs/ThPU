"""Notebook orchestration. External workers and logs are isolated per run."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import shutil
import subprocess
import sys
import tempfile
import time

PINNED_GGUF = "731ece8d06dc7eda6f6572997feb9ee1258db0784827e642909d9b565641937b"

def sha(path):
    result=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda:handle.read(8<<20),b""): result.update(block)
    return result.hexdigest()

class Run:
    def __init__(self,root,output,source_sha):
        self.root=Path(root)
        self.output=Path(output)
        self.source_sha=source_sha
        self.env={**os.environ,"PYTHONPATH":str(self.root),"OPENBLAS_NUM_THREADS":"1",
                  "OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","PYTEST_DISABLE_PLUGIN_AUTOLOAD":"1"}
        self.env.pop("PYTEST_ADDOPTS",None)
        self.outcomes={}
        self.commands=[]
        self.output.mkdir(parents=True,exist_ok=True)
    def status(self,key,state,detail=""):
        self.outcomes[key]={"state":state,"detail":detail}
        (self.output/"status.json").write_text(json.dumps(self.outcomes,indent=2))
        print(key,state,detail,flush=True)
    def command(self,name,cmd,env=None):
        cmd=[str(c) for c in cmd]
        self.commands.append({"stage":name,"argv":cmd})
        (self.output/"commands.json").write_text(json.dumps(self.commands,indent=2))
        log=self.output/(name+".log")
        with log.open("w") as f:
            proc=subprocess.Popen(cmd,cwd=self.root,env={**self.env,**(env or {})},
                                  stdout=f,stderr=subprocess.STDOUT,text=True,start_new_session=True)
            start=time.monotonic()
            try:
                while proc.poll() is None:
                    try:proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        print(f"{name} still running ({time.monotonic()-start:.0f}s); {log.name}",flush=True)
            except BaseException:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                raise
        if proc.returncode:
            raise RuntimeError(f"{name} exited {proc.returncode}. {log.read_text(errors='replace')[-2000:]}")
        return log
    def stage(self,key,fn):
        self.status(key,"running")
        try:
            result=fn()
        except Exception as e:
            self.status(key,"failed",str(e))
            return None
        self.status(key,"completed")
        return result
    def get_wheel(self,cache,arch,nvcc):
        """A successful wheel can be reused after a kernel restart on the same ABI."""
        ident={"source":self.source_sha,"python":sys.implementation.cache_tag,
               "arch":arch,"nvcc":nvcc,"platform":platform.platform()}
        key=hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()[:20]
        base=Path(cache).expanduser().resolve()/key
        base.mkdir(parents=True,exist_ok=True)
        with (base/"lock").open("a+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            meta=base/"wheel.json"
            if meta.is_file():
                saved=json.loads(meta.read_text())
                wheel=base/saved["name"]
                if saved["identity"]==ident and wheel.is_file() and sha(wheel)==saved["sha"]:
                    print("Using previously verified patched wheel",wheel.name,flush=True)
                    return wheel
            # Build into a unique path so an interrupted build never looks complete.
            temp=Path(tempfile.mkdtemp(prefix="thpu_build_",dir=base))
            try:
                self.command("cuda-wheel-build",[sys.executable,"ggml_hook/build_hook.py","--work",temp/"build",
                                                 "--cuda-arch",arch])
                wheels=list((temp/"build/wheels").glob("*.whl"))
                if len(wheels)!=1:raise RuntimeError("Expected one patched llama.cpp wheel")
                wheel=base/wheels[0].name
                os.replace(wheels[0],wheel)
                tmp=meta.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(name=wheel.name,sha=sha(wheel),identity=ident),indent=2))
                os.replace(tmp,meta)
                return wheel
            finally:
                shutil.rmtree(temp,ignore_errors=True)
    def setup_cuda(self,cache,arch):
        nvcc=shutil.which("nvcc")
        if not nvcc:
            raise RuntimeError("nvcc is unavailable. Choose a CUDA toolkit GPU runtime to build the hook.")
        nvcc_ver=subprocess.check_output([nvcc,"--version"],text=True)
        wheel=self.get_wheel(cache,arch,nvcc_ver)
        target=Path(tempfile.mkdtemp(prefix="thpu_patched_binding_"))
        self.command("binding-dependencies",[sys.executable,"-m","pip","install","diskcache","jinja2","typing-extensions"])
        self.command("install-verified-wheel",[sys.executable,"-m","pip","install","--no-deps","--target",target,wheel])
        env={"PYTHONPATH":os.pathsep.join((str(target),str(self.root)))}
        self.command("verify-binding",[sys.executable,"-c","import sys, llama_cpp as lc; "
                     "from pathlib import Path; assert Path(lc.__file__).resolve().is_relative_to(Path(sys.argv[1])); "
                     "assert lc.__version__=='0.3.36'; lc.llama_backend_init(); assert lc.llama_supports_gpu_offload(); "
                     "print(lc.__file__)",target],env)
        (self.output/"wheel.json").write_text(json.dumps({"file":wheel.name,"sha256":sha(wheel),"nvcc":nvcc_ver},indent=2))
        return env
    def checkpoint(self,local):
        if local:
            model=Path(local).expanduser().resolve()
        else:
            from huggingface_hub import hf_hub_download
            model=Path(hf_hub_download("bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF",
                                       "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf"))
        if not model.is_file() or sha(model)!=PINNED_GGUF:
            raise RuntimeError("Missing or different GGUF. Use the pinned DeepSeek Q4_K_M checkpoint.")
        return model
