worker_source = 'import os, sys, json, time, subprocess\nfrom pathlib import Path\nfrom http.server import HTTPServer, BaseHTTPRequestHandler\nfrom concurrent.futures import ThreadPoolExecutor\nimport numpy as np\n\nmode, ready = sys.argv[1:]\nN, B = 4096, 512\nL = 2*N\nrng = np.random.default_rng(1701)\nc, r = rng.normal(size=(2,N))\nr[0] = c[0]\nemb = np.r_[c, 0., r[:0:-1]]\ncpu = mode == "cpu_fft16"\nif cpu:\n    from scipy.fft import rfft, irfft\n    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""\n    h = rfft(emb)\n    pool = ThreadPoolExecutor(6)\n    y = np.empty((N,B))\n    def apply(x):\n        def block(j):\n            p = np.zeros((16,L))\n            p[:,:N] = x[:,j:j+16].T\n            f = rfft(p,workers=1)\n            f *= h\n            y[:,j:j+16] = irfft(f,n=L,workers=1)[:,:N].T\n        list(pool.map(block,range(0,B,16)))\n        return y.tobytes()\nelse:\n    import torch\n    assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name()\n    torch.cuda.reset_peak_memory_stats()\n    gx = torch.empty((N,B),device="cuda",dtype=torch.float64)\n    gy = torch.empty_like(gx)\n    hx = torch.empty((N,B),dtype=torch.float64,pin_memory=True)\n    hy = torch.empty_like(hx,pin_memory=True)\n    if mode == "gpu_dense":\n        from scipy.linalg import toeplitz\n        T = torch.from_numpy(toeplitz(c,r)).cuda()\n    else:\n        w = int(mode.split("fft")[-1])\n        h = torch.fft.rfft(torch.from_numpy(emb).cuda())\n        p = torch.zeros((w,L),device="cuda",dtype=torch.float64)\n        f = torch.empty((w,L//2+1),device="cuda",dtype=torch.complex128)\n        v = torch.empty_like(p)\n    @torch.inference_mode()\n    def apply(x):\n        np.copyto(hx.numpy(),x)\n        gx.copy_(hx,non_blocking=True)\n        if mode == "gpu_dense":\n            torch.mm(T,gx,out=gy)\n        else:\n            for j in range(0,B,w):\n                p[:,:N].copy_(gx[:,j:j+w].T)\n                torch.fft.rfft(p,out=f)\n                f.mul_(h)\n                torch.fft.irfft(f,n=L,out=v)\n                gy[:,j:j+w].copy_(v[:,:N].T)\n        hy.copy_(gy,non_blocking=True)\n        torch.cuda.synchronize()\n        return hy.numpy().tobytes()\n\nclass Handler(BaseHTTPRequestHandler):\n    def log_message(self,*args): pass\n    def do_POST(self):\n        if self.path != "/apply" or int(self.headers.get("Content-Length",0)) != 8*N*B:\n            return self.send_error(400)\n        raw = self.rfile.read(8*N*B)\n        start = time.perf_counter_ns()\n        body = apply(np.frombuffer(raw,"<f8").reshape(N,B))\n        elapsed = (time.perf_counter_ns()-start)/1e6\n        self.send_response(200)\n        self.send_header("X-WARP-Apply-ms",str(elapsed))\n        self.send_header("Content-Length",str(len(body)))\n        self.end_headers()\n        self.wfile.write(body)\n    def do_GET(self):\n        data = {"mode":mode}\n        if not cpu:\n            data.update(peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,\n                        peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)\n        body = json.dumps(data).encode()\n        self.send_response(200)\n        self.send_header("Content-Length",str(len(body)))\n        self.end_headers()\n        self.wfile.write(body)\n\nserver = HTTPServer(("127.0.0.1",0),Handler)\ntmp = Path(ready+".tmp")\ntmp.write_text(str(server.server_port))\ntmp.replace(ready)\nserver.serve_forever()\n'
import os, sys, subprocess, time, json, shutil, hashlib
from pathlib import Path
from datetime import datetime,timezone
import numpy as np, pandas as pd, requests
from scipy.linalg import toeplitz
from threadpoolctl import threadpool_limits
from IPython.display import display

def journal():
    import torch
    gpu = torch.cuda.is_available()
    if gpu and "A100" not in torch.cuda.get_device_name():
        gpu = False
    print("A100 plus CPU" if gpu else "CPU-only journal; A100 gate pending")
    folder = Path("/content") / ("warp_journal_v2_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    folder.mkdir()
    (folder/"service.py").write_text(worker_source)
    (folder/"journal_cell.py").write_text(get_ipython().history_manager.input_hist_raw[-1])
    (folder/"environment.json").write_text(json.dumps(dict(python=sys.version,torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name() if gpu else None)))
    rng = np.random.default_rng(1701)
    c,r = rng.normal(size=(2,4096))
    r[0] = c[0]
    xs = [rng.normal(size=(4096,512)) for _ in range(2)]
    with threadpool_limits(limits=6):
        T = toeplitz(c,r)
        refs = [T@x for x in xs]
        del T
    bodies = [x.tobytes() for x in xs]
    modes = ["cpu_fft16"] + (["gpu_dense","gpu_fft512","gpu_fft128","gpu_fft64","gpu_fft16"] if gpu else [])
    rows, stats = [], []
    with requests.Session() as session:
        session.trust_env = False
        for mode in modes:
            ready = folder/(mode+".port")
            log = folder/(mode+".log")
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            if mode.startswith("cpu"): env["CUDA_VISIBLE_DEVICES"]=""
            with log.open("w") as stream:
                proc = subprocess.Popen([sys.executable,str(folder/"service.py"),mode,str(ready)],env=env,stdout=stream,stderr=subprocess.STDOUT)
                try:
                    until = time.monotonic()+120
                    while not ready.exists():
                        if proc.poll() is not None or time.monotonic()>until:
                            raise RuntimeError(log.read_text() or "Worker startup timeout")
                        time.sleep(.05)
                    url="http://127.0.0.1:"+ready.read_text()
                    for k in range(-2,12):
                        i=k%2
                        start=time.perf_counter_ns()
                        res=session.post(url+"/apply",data=bodies[i],timeout=120)
                        res.raise_for_status()
                        body=res.content
                        elapsed=(time.perf_counter_ns()-start)/1e6
                        with threadpool_limits(limits=6):
                            error=np.linalg.norm(np.frombuffer(body,"<f8").reshape(4096,512)-refs[i])/np.linalg.norm(refs[i])
                        if not np.isfinite(error) or error>1e-10: raise ValueError((mode,k,error))
                        if k>=0: rows.append(dict(mode=mode,trial=k,input=i,client_ms=elapsed,apply_ms=float(res.headers["X-WARP-Apply-ms"]),relative_error=error))
                    reply=session.get(url+"/stats",timeout=10)
                    reply.raise_for_status()
                    stats.append(reply.json())
                    pd.DataFrame(rows).to_csv(folder/"requests.csv",index=False)
                    print(mode,"12/12 passed")
                finally:
                    proc.terminate()
                    try: proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
    summary=pd.DataFrame(rows).groupby("mode").agg(client_median_ms=("client_ms","median"),client_p90_ms=("client_ms",lambda s:s.quantile(.9)),apply_ms=("apply_ms","median"),worst_error=("relative_error","max")).join(pd.DataFrame(stats).set_index("mode"))
    display(summary)
    summary.to_csv(folder/"summary.csv")
    verdict={"A100_gate":"pending"}
    if gpu:
        d,b=summary.loc["gpu_dense"],summary.loc["gpu_fft64"]
        saving=1-b.peak_allocated_MiB/d.peak_allocated_MiB
        ratio=b.client_median_ms/d.client_median_ms
        verdict=dict(memory_saving=float(saving),latency_ratio=float(ratio),passed=bool(saving>=.60 and ratio<=1.10))
    print(verdict)
    (folder/"verdict.json").write_text(json.dumps(verdict))
    return shutil.make_archive(str(folder),"zip",folder)
journal_zip=journal()