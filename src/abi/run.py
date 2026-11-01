from pathlib import Path
import hashlib, os, platform, subprocess, sys
import numpy as np
d=Path(__file__).resolve().parent
os.chdir(d)
flags=Path("/proc/cpuinfo").read_text().split("flags",1)[-1].splitlines()[0].split()
if platform.machine()!="x86_64" or not {"avx","fma"}<=set(flags):
    raise RuntimeError("Requires x86-64 with AVX and FMA.")
subprocess.run(["gcc","-O2","client.c","-ldl","-o","client"],check=True)
subprocess.run(["gcc","-O2","-shared","-fPIC","shim.c","kernel.S","-o","shim.so"],check=True)
binary=hashlib.sha256(Path("client").read_bytes()).hexdigest()
print("Client SHA-256:",binary,flush=True)
backends=[("WARP ASM",str(d/"shim.so"),str(d/"shim.so"))]
try:
    import torch
    if torch.cuda.is_available():
        torch.empty(1,device="cuda")
        # Force the real BLAS library to load, then find its installed filepath.
        v=torch.ones((2,2),device="cuda"); (v@v).cpu()
        maps=Path("/proc/self/maps").read_text().splitlines()
        def find(prefix):
            paths={line.split()[-1] for line in maps if "/"+prefix in line}
            return next(p for p in paths if Path(p).name.startswith(prefix) and Path(p).is_file())
        backends.insert(0,("NVIDIA",find("libcudart.so"),find("libcublas.so")))
        print("GPU:",torch.cuda.get_device_name())
except ImportError:
    pass
rng=np.random.default_rng(1701)
for n in [1,7,8,9,4099,1048579]:
    x,y=rng.standard_normal((2,n)).astype("float32")
    np.concatenate([x,y]).tofile("input.bin")
    ref=(0.375*x.astype("float64")+y.astype("float64")).astype("float32")
    for label,rt,blas in backends:
        env=os.environ.copy()
        if label=="WARP ASM":env["CUDA_VISIBLE_DEVICES"]=""
        subprocess.run([str(d/"client"),rt,blas,str(n),"input.bin","output.bin"],env=env,check=True)
        out=np.fromfile("output.bin",dtype=np.float32)
        assert out.size==n
        np.testing.assert_allclose(out,ref,rtol=2e-7,atol=2e-7)
        print(f"{label:9} N={n:8} PASS max_abs={np.max(abs(out-ref)):.3g}")
if len(backends)==1:print("CPU compatibility gate passed; NVIDIA control pending.")
