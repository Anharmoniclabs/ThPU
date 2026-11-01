import os,zipfile,glob,time,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
from scipy import signal,fft
from scipy.linalg import toeplitz
from threadpoolctl import threadpool_limits
from pathlib import Path
src=(Path(__file__).resolve().parents[1]/'evidence/service/service.py').read_text()
N,B=4096,512
rng=np.random.default_rng(212)
c=np.zeros(N); delays=[0,480,1104,1920]; gains=[1,.45,-.23,.11]; c[delays]=gains
r=np.zeros(N);r[0]=1
env=dict(OS=None)
sys.argv=['service','cpu_fft16','unused']
exec(src[:src.index('class Handler')].replace('c, r = rng.normal(size=(2,N))','c,r=coeffs'),env:=dict(coeffs=(c,r)))
T=toeplitz(c,r); h=c[:1921,None]
def taps(x):
 y=x.copy()
 for d,g in zip(delays[1:],gains[1:]): y[d:]+=g*x[:-d]
 return y.tobytes()
def run():
 methods={'WARP':env['apply'],'sparse taps':taps,'dense':lambda x:(T@x).tobytes(),'SciPy FFT':lambda x:signal.fftconvolve(x,h,axes=0)[:N].tobytes(),'SciPy overlap-add':lambda x:signal.oaconvolve(x,h,axes=0)[:N].tobytes()}
 ts={k:[] for k in methods};err={k:0. for k in methods}
 for seed in (11,12):
  g=np.random.default_rng(seed); t=np.arange(N)[:,None]/48000
  x=np.ascontiguousarray(np.sin(2*np.pi*t*g.uniform(100,3000,B))+0.15*g.normal(size=(N,B)))
  ref=np.frombuffer(taps(x),dtype='d')
  for k,f in methods.items():
   a=np.frombuffer(f(x),dtype='d'); err[k]=max(err[k],np.linalg.norm(a-ref)/np.linalg.norm(ref))
  for rep in range(5):
   for k in g.permutation(list(methods)):
    start=time.perf_counter(); methods[k](x);ts[k].append((time.perf_counter()-start)*1000)
 for k in methods:print(k,np.percentile(ts[k],[50,90]),err[k])
with threadpool_limits(6),fft.set_workers(6):run()
