#!/usr/bin/env python3
"""WARP-003: trainable topological/spectral character language model.

Research prototype, not a quantum simulator. A periodic 2-D cell complex supplies
vertex-edge incidence; learned vertex/edge features and Fourier phases define a
real-valued, differentiable token mixer. Includes matched parameter-count baseline.
"""
import argparse, json, math, random, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_TEXT = ("The river carries a signal through the city. The signal changes with time. "
"A small machine learns the pattern of the signal. Every vertex holds a state, "
"and every edge carries a message. A phase shift changes the message. "
"The next word depends on the words before it. We test predictions carefully.\n") * 140

def incidence(side, device):
    # directed horizontal/vertical edges on periodic square grid
    n = side * side
    mat = torch.zeros(n, 2*n, device=device)
    for y in range(side):
        for x in range(side):
            u = y*side+x
            v = y*side+(x+1)%side
            w = ((y+1)%side)*side+x
            mat[u, 2*u] = -1; mat[v, 2*u] = 1
            mat[u, 2*u+1] = -1; mat[w, 2*u+1] = 1
    return mat

class TopoSpectralMixer(nn.Module):
    def __init__(self, dim, side):
        super().__init__()
        n = side*side
        assert dim % n == 0, 'width must be divisible by side²'
        self.n = n; self.groups = dim//n
        self.register_buffer('B', incidence(side, 'cpu'))
        self.edge_weights = nn.Parameter(torch.randn(self.groups, 2*n)*0.015)
        self.vertex_potential = nn.Parameter(torch.zeros(self.groups, n))
        self.phase = nn.Parameter(torch.zeros(self.groups, n//2+1))
        self.gate = nn.Parameter(torch.tensor(-1.5))
        self.proj = nn.Linear(dim,dim)
    def forward(self,x):
        b,t,d=x.shape
        z=x.reshape(b,t,self.groups,self.n)
        # Graph Laplacian L=B diag(softplus(w)) B^T; positive semidefinite.
        B=self.B
        L=torch.einsum('ve,ge,we->gvw',B,F.softplus(self.edge_weights),B)
        graph=torch.einsum('gvw,btgw->btgv',L,z)
        # FFT over vertex index, learn a unit-modulus spectral phase.
        ft=torch.fft.rfft(z,dim=-1)
        # DC and Nyquist must remain real to preserve real-valued inverse.
        phases=self.phase.clone()
        phases=torch.cat((torch.zeros_like(phases[:,:1]),phases[:,1:-1],torch.zeros_like(phases[:,-1:])),dim=-1)
        rotated=torch.fft.irfft(ft*torch.exp(1j*phases)[None,None,:,:],n=self.n,dim=-1)
        mixed=(rotated-z)-0.1*graph + self.vertex_potential[None,None,:,:]*z
        return self.proj(mixed.reshape(b,t,d))*torch.sigmoid(self.gate)

class Block(nn.Module):
    def __init__(self,dim,heads,side,variant):
        super().__init__()
        self.norm1=nn.LayerNorm(dim)
        self.attn=nn.MultiheadAttention(dim,heads,batch_first=True,dropout=0)
        self.norm2=nn.LayerNorm(dim)
        self.ff=nn.Sequential(nn.Linear(dim,4*dim),nn.GELU(),nn.Linear(4*dim,dim))
        self.mixer=TopoSpectralMixer(dim,side) if variant=='warp' else nn.Linear(dim,dim)
    def forward(self,x):
        t=x.size(1)
        mask=torch.ones(t,t,device=x.device,dtype=torch.bool).triu(1)
        y=self.norm1(x)
        x=x+self.attn(y,y,y,attn_mask=mask,need_weights=False)[0]
        x=x+self.mixer(self.norm2(x))
        return x+self.ff(self.norm2(x))

class LM(nn.Module):
    def __init__(self,vocab,context,dim,heads,layers,side,variant):
        super().__init__()
        self.emb=nn.Embedding(vocab,dim)
        self.pos=nn.Embedding(context,dim)
        self.blocks=nn.ModuleList([Block(dim,heads,side,variant) for _ in range(layers)])
        self.norm=nn.LayerNorm(dim)
        self.head=nn.Linear(dim,vocab,bias=False)
        self.context=context
    def forward(self,idx,targets=None):
        b,t=idx.shape
        x=self.emb(idx)+self.pos(torch.arange(t,device=idx.device))
        for layer in self.blocks:x=layer(x)
        logits=self.head(self.norm(x))
        loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),targets.reshape(-1)) if targets is not None else None
        return logits,loss

def batch(data,context,batch_size,device):
    starts=torch.randint(0,len(data)-context-1,(batch_size,))
    x=torch.stack([data[i:i+context] for i in starts]).to(device)
    y=torch.stack([data[i+1:i+context+1] for i in starts]).to(device)
    return x,y

@torch.no_grad()
def evaluate(model,data,context,batch_size,device,batches=8):
    model.eval(); scores=[]
    for _ in range(batches):
        x,y=batch(data,context,batch_size,device)
        scores.append(model(x,y)[1].item())
    model.train()
    return sum(scores)/len(scores)

@torch.no_grad()
def generate(model,stoi,itos,prompt,device,length=150,temperature=0.8):
    model.eval()
    ids=[stoi.get(c,0) for c in prompt]
    for _ in range(length):
        x=torch.tensor([ids[-model.context:]],device=device)
        logits,_=model(x)
        probs=F.softmax(logits[0,-1]/temperature,dim=-1)
        ids.append(int(torch.multinomial(probs,1)))
    return ''.join(itos[i] for i in ids)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--text',type=str,default='')
    p.add_argument('--output',default='warp003_run')
    p.add_argument('--steps',type=int,default=120)
    p.add_argument('--batch-size',type=int,default=12)
    p.add_argument('--context',type=int,default=48)
    p.add_argument('--width',type=int,default=64)
    p.add_argument('--heads',type=int,default=4)
    p.add_argument('--layers',type=int,default=2)
    p.add_argument('--side',type=int,default=4)
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='auto')
    p.add_argument('--compare',action='store_true',help='train a standard linear mixer baseline with same settings')
    p.add_argument('--log-every',type=int,default=20)
    args=p.parse_args()
    assert args.width%(args.side**2)==0
    torch.manual_seed(args.seed); random.seed(args.seed)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    raw=Path(args.text).read_text(encoding='utf-8') if args.text else DEFAULT_TEXT
    assert len(raw)>args.context*12,'Need longer corpus'
    chars=sorted(set(raw)); stoi={c:i for i,c in enumerate(chars)}
    ids=torch.tensor([stoi[c] for c in raw],dtype=torch.long)
    split=int(0.9*len(ids)); train=ids[:split]; val=ids[split:]
    assert len(val)>args.context+2
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    results={}
    for variant in (['baseline','warp'] if args.compare else ['warp']):
        torch.manual_seed(args.seed)
        model=LM(len(chars),args.context,args.width,args.heads,args.layers,args.side,variant).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
        nparams=sum(p.numel() for p in model.parameters())
        history=[];start=time.perf_counter()
        for step in range(1,args.steps+1):
            x,y=batch(train,args.context,args.batch_size,device)
            _,loss=model(x,y)
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            if step==1 or step%args.log_every==0 or step==args.steps:
                v=evaluate(model,val,args.context,args.batch_size,device)
                record={'step':step,'train_loss':round(loss.item(),6),'val_loss':round(v,6)}
                history.append(record)
                print(variant,record,flush=True)
        elapsed=time.perf_counter()-start
        sample=generate(model,stoi,chars,'The ',device)
        torch.save({'model':model.state_dict(),'config':vars(args),'variant':variant,'chars':chars},out/f'{variant}.pt')
        results[variant]={'parameters':nparams,'seconds':round(elapsed,3),'history':history,'sample':sample,'val_loss':history[-1]['val_loss']}
    (out/'results.json').write_text(json.dumps(results,indent=2))
    print('OUTPUT',out.resolve());print(json.dumps({k:{'parameters':v['parameters'],'seconds':v['seconds'],'val_loss':v['val_loss']} for k,v in results.items()},indent=2))

if __name__=='__main__':main()
