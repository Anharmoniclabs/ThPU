import sys,time,json,statistics,copy,platform
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).parent))
from warp_topological_lm import LM,TopoSpectralMixer
from warp004_benchmark import StencilMixer
from torch.nn import functional as F

torch.set_num_threads(1)
def bench(fn,n=35):
 with torch.inference_mode():
  for _ in range(8):fn()
  ts=[]
  for _ in range(n):
   start=time.perf_counter_ns();fn();ts.append((time.perf_counter_ns()-start)/1e6)
 return statistics.median(ts)

class SparseIncidenceMixer(TopoSpectralMixer):
 def forward(self,x):
  b,t,d=x.shape;z=x.reshape(b,t,self.groups,self.n)
  B=self.B
  # O(E) incidence operator, no dense Laplacian
  src,dst=(B==-1).float().argmax(0),(B==1).float().argmax(0)
  delta=z.index_select(-1,dst)-z.index_select(-1,src)
  flux=F.softplus(self.edge_weights)[None,None]*delta
  graph=torch.zeros_like(z)
  graph.scatter_add_(-1,src.expand(self.groups,-1)[None,None].expand(b,t,-1,-1),-flux)
  graph.scatter_add_(-1,dst.expand(self.groups,-1)[None,None].expand(b,t,-1,-1),flux)
  ft=torch.fft.rfft(z,dim=-1)
  phase=torch.cat((torch.zeros_like(self.phase[:,:1]),self.phase[:,1:-1],torch.zeros_like(self.phase[:,-1:])),dim=-1)
  rotated=torch.fft.irfft(ft*torch.exp(1j*phase)[None,None],n=self.n,dim=-1)
  mixed=rotated-z-0.1*graph+self.vertex_potential[None,None]*z
  return self.proj(mixed.reshape(b,t,d))*torch.sigmoid(self.gate)

def main():
 torch.manual_seed(27)
 ckroot=Path('/mnt/data/warp_lm/live_run')
 cpw=torch.load(ckroot/'warp.pt',map_location='cpu',weights_only=True)
 cpb=torch.load(ckroot/'baseline.pt',map_location='cpu',weights_only=True)
 c=cpw['config'];v=len(cpw['chars'])
 warp=LM(v,c['context'],c['width'],c['heads'],c['layers'],c['side'],'warp');warp.load_state_dict(cpw['model']);warp.eval()
 base=LM(v,c['context'],c['width'],c['heads'],c['layers'],c['side'],'baseline');base.load_state_dict(cpb['model']);base.eval()
 stencil=copy.deepcopy(warp)
 sparse=copy.deepcopy(warp)
 for blk in stencil.blocks:
  new=StencilMixer(c['width'],c['side']);new.load_state_dict(blk.mixer.state_dict());blk.mixer=new
 for blk in sparse.blocks:
  new=SparseIncidenceMixer(c['width'],c['side']);new.load_state_dict(blk.mixer.state_dict());blk.mixer=new
 models={'baseline_linear':base,'warp_dense':warp,'warp_sparse_incidence':sparse,'warp_stencil':stencil}
 rows=[]
 for batch in [1,8,32]:
  for seq in [16,48]:
   ids=torch.randint(v,(batch,seq))
   with torch.inference_mode():
    ref=warp(ids)[0]
    errs={name:float((m(ids)[0]-ref).abs().max()) for name,m in models.items() if name.startswith('warp_')}
    timings={name:bench(lambda m=m:m(ids)) for name,m in models.items()}
   rows.append({'batch':batch,'tokens':seq,'latency_ms':{k:round(t,4) for k,t in timings.items()},'warp_max_abs_logit_error':errs,'stencil_vs_baseline_speedup':round(timings['baseline_linear']/timings['warp_stencil'],3)})
 # Isolate structured graph operation from dense graph computation and a generic sparse incidence implementation.
 operators=[]
 for side,width in [(4,64),(8,128),(16,256)]:
  x=torch.randn(2,128,width)
  a=TopoSpectralMixer(width,side).eval();b=StencilMixer(width,side).eval();s=SparseIncidenceMixer(width,side).eval()
  b.load_state_dict(a.state_dict());s.load_state_dict(a.state_dict())
  with torch.inference_mode():
   ref=a(x)
   operators.append({'side':side,'width':width,'dense_ms':round(bench(lambda:a(x)),4),'generic_sparse_ms':round(bench(lambda:s(x)),4),'stencil_ms':round(bench(lambda:b(x)),4),'stencil_error':float((ref-b(x)).abs().max()),'generic_sparse_error':float((ref-s(x)).abs().max())})
 result={'environment':{'torch':torch.__version__,'cpu':platform.processor(),'threads':torch.get_num_threads()},'trained_model_comparison':rows,'operator_comparison':operators,'parameters':{k:sum(p.numel() for p in m.parameters()) for k,m in models.items()},'interpretation':'All methods run on CPU; matched WARP implementations share weights. Baseline model has different trained weights. No evidence of intrinsic topological superiority.'}
 out=Path('/mnt/data/warp_lm/warp005_results.json');out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
