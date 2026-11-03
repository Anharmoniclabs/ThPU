import sys,time,json,copy,statistics
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).parent))
from warp_topological_lm import LM,TopoSpectralMixer

torch.set_num_threads(1)
class StencilMixer(TopoSpectralMixer):
 def forward(self,x):
  b,t,d=x.shape; s=int(self.n**.5); z=x.reshape(b,t,self.groups,s,s)
  w=F.softplus(self.edge_weights).reshape(self.groups,s,s,2)
  # Edge e=(u->right/down); weighted graph Laplacian sum w(u,v)*(z_u-z_v)
  wr=w[...,0][None,None]; wd=w[...,1][None,None]
  graph=wr*(z-z.roll(-1,-1))+wr.roll(1,-1)*(z-z.roll(1,-1)) +wd*(z-z.roll(-1,-2))+wd.roll(1,-2)*(z-z.roll(1,-2))
  zz=z.reshape(b,t,self.groups,self.n)
  ft=torch.fft.rfft(zz,dim=-1)
  phases=torch.cat((torch.zeros_like(self.phase[:,:1]),self.phase[:,1:-1],torch.zeros_like(self.phase[:,-1:])),dim=-1)
  rotated=torch.fft.irfft(ft*torch.exp(1j*phases)[None,None,:,:],n=self.n,dim=-1)
  mixed=rotated-zz-0.1*graph.reshape(b,t,self.groups,self.n)+self.vertex_potential[None,None,:,:]*zz
  return self.proj(mixed.reshape(b,t,d))*torch.sigmoid(self.gate)

def bench(fn,reps=25):
 for _ in range(4):fn()
 times=[]
 for _ in range(reps):
  t=time.perf_counter();fn();times.append((time.perf_counter()-t)*1000)
 return statistics.median(times)

def run():
 torch.manual_seed(12); results=[]
 for side,dim,tokens in [(4,64,128),(8,128,128),(16,256,128),(16,256,512)]:
  old=TopoSpectralMixer(dim,side); new=StencilMixer(dim,side);new.load_state_dict(old.state_dict())
  x=torch.randn(2,tokens,dim)
  with torch.no_grad(): err=(old(x)-new(x)).abs().max().item(); a=bench(lambda:old(x));b=bench(lambda:new(x))
  # gradient equivalence, separately fresh input
  xx=x.clone().requires_grad_(); yy=x.clone().requires_grad_();old(xx).square().mean().backward();new(yy).square().mean().backward()
  grad=(xx.grad-yy.grad).abs().max().item()
  results.append(dict(side=side,width=dim,tokens=tokens,dense_ms=round(a,3),stencil_ms=round(b,3),speedup=round(a/b,2),max_output_error=err,max_input_grad_error=grad))
 # Full model test using existing checkpoint and replacing layers without retraining
 cp=torch.load('/mnt/data/warp_lm/live_run/warp.pt',map_location='cpu',weights_only=True)
 cfg=cp['config'];chars=cp['chars'];model=LM(len(chars),cfg['context'],cfg['width'],cfg['heads'],cfg['layers'],cfg['side'],'warp');model.load_state_dict(cp['model']);model.eval()
 optimized=copy.deepcopy(model)
 for block in optimized.blocks:
  old=block.mixer; new=StencilMixer(cfg['width'],cfg['side']);new.load_state_dict(old.state_dict());block.mixer=new
 ids=torch.randint(len(chars),(8,cfg['context']))
 with torch.no_grad():
  max_logit_error=(model(ids)[0]-optimized(ids)[0]).abs().max().item()
  old_ms=bench(lambda:model(ids),20);new_ms=bench(lambda:optimized(ids),20)
 result={'operator_benchmarks':results,'full_model':{'max_logit_error':max_logit_error,'original_ms':round(old_ms,3),'optimized_ms':round(new_ms,3),'speedup':round(old_ms/new_ms,2)},'environment':{'torch':torch.__version__,'device':'cpu','threads':1}}
 out=Path('/mnt/data/warp_lm/warp004_results.json');out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':run()
