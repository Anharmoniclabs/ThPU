import os, sys, json, time, subprocess
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from concurrent.futures import ThreadPoolExecutor
import numpy as np

mode, ready = sys.argv[1:]
N, B = 4096, 512
L = 2*N
rng = np.random.default_rng(1701)
c, r = rng.normal(size=(2,N))
r[0] = c[0]
emb = np.r_[c, 0., r[:0:-1]]
cpu = mode == "cpu_fft16"
if cpu:
    from scipy.fft import rfft, irfft
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    h = rfft(emb)
    pool = ThreadPoolExecutor(6)
    y = np.empty((N,B))
    def apply(x):
        def block(j):
            p = np.zeros((16,L))
            p[:,:N] = x[:,j:j+16].T
            f = rfft(p,workers=1)
            f *= h
            y[:,j:j+16] = irfft(f,n=L,workers=1)[:,:N].T
        list(pool.map(block,range(0,B,16)))
        return y.tobytes()
else:
    import torch
    assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name()
    torch.cuda.reset_peak_memory_stats()
    gx = torch.empty((N,B),device="cuda",dtype=torch.float64)
    gy = torch.empty_like(gx)
    hx = torch.empty((N,B),dtype=torch.float64,pin_memory=True)
    hy = torch.empty_like(hx,pin_memory=True)
    if mode == "gpu_dense":
        from scipy.linalg import toeplitz
        T = torch.from_numpy(toeplitz(c,r)).cuda()
    else:
        w = int(mode.split("fft")[-1])
        h = torch.fft.rfft(torch.from_numpy(emb).cuda())
        p = torch.zeros((w,L),device="cuda",dtype=torch.float64)
        f = torch.empty((w,L//2+1),device="cuda",dtype=torch.complex128)
        v = torch.empty_like(p)
    @torch.inference_mode()
    def apply(x):
        np.copyto(hx.numpy(),x)
        gx.copy_(hx,non_blocking=True)
        if mode == "gpu_dense":
            torch.mm(T,gx,out=gy)
        else:
            for j in range(0,B,w):
                p[:,:N].copy_(gx[:,j:j+w].T)
                torch.fft.rfft(p,out=f)
                f.mul_(h)
                torch.fft.irfft(f,n=L,out=v)
                gy[:,j:j+w].copy_(v[:,:N].T)
        hy.copy_(gy,non_blocking=True)
        torch.cuda.synchronize()
        return hy.numpy().tobytes()

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_POST(self):
        if self.path != "/apply" or int(self.headers.get("Content-Length",0)) != 8*N*B:
            return self.send_error(400)
        raw = self.rfile.read(8*N*B)
        start = time.perf_counter_ns()
        body = apply(np.frombuffer(raw,"<f8").reshape(N,B))
        elapsed = (time.perf_counter_ns()-start)/1e6
        self.send_response(200)
        self.send_header("X-WARP-Apply-ms",str(elapsed))
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        data = {"mode":mode}
        if not cpu:
            data.update(peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                        peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)

server = HTTPServer(("127.0.0.1",0),Handler)
tmp = Path(ready+".tmp")
tmp.write_text(str(server.server_port))
tmp.replace(ready)
server.serve_forever()
