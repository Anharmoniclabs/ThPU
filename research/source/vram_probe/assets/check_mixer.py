"""Forward parity for a CPU NumPy transcription of WARP003's saved char LM."""
from pathlib import Path
from collections import OrderedDict
import hashlib, json, io, pickle, zipfile
import numpy as np
from scipy.special import erf, softmax, expit

filename = Path(__file__).parent / "warp.pt"
with zipfile.ZipFile(filename) as z:
    # Whitelist only the three object types used by this checked float32 archive.
    def tensor(storage, offset, shape, stride, _grad, _hooks):
        return np.ndarray(shape, dtype='<f4', buffer=storage, offset=4*offset,
                          strides=tuple(4*s for s in stride))
    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            return {("collections", "OrderedDict"):OrderedDict,
                    ("torch", "FloatStorage"):"f32",
                    ("torch._utils", "_rebuild_tensor_v2"):tensor}[(module,name)]
        def persistent_load(self, key):
            kind, dtype, idx, _, size = key
            assert kind=="storage" and dtype=="f32"
            raw=z.read("warp/data/"+idx)
            assert len(raw)==size*4
            return raw
    checkpoint=Reader(io.BytesIO(z.read("warp/data.pkl"))).load()
cfg=checkpoint['config']; w=checkpoint['model']
chars=checkpoint['chars']
s=cfg['side']; n=s*s; width=cfg['width']; groups=width//n
u=np.repeat(np.arange(n),2)
grid=np.arange(n).reshape(s,s)
v=np.stack((np.roll(grid,-1,1),np.roll(grid,-1,0)),axis=-1).ravel()
def linear(x,name):
    y=x@w[name+".weight"].T
    if name+".bias" in w: y+=w[name+".bias"]
    return y
def norm(x,name):
    return (x - x.mean(axis=-1,keepdims=True))/np.sqrt(x.var(axis=-1,keepdims=True)+1e-5)*w[name+".weight"]+w[name+".bias"]
def forward(ids, use_edges):
    x=w["emb.weight"][ids]+w["pos.weight"][np.arange(len(ids))]
    for layer in range(cfg['layers']):
        p=f'blocks.{layer}.'
        y=norm(x,p+'norm1')
        qkv=y@w[p+'attn.in_proj_weight'].T+w[p+'attn.in_proj_bias']
        h=cfg['heads']; dh=width//h
        q,k,vv=[t.reshape(-1,h,dh).transpose(1,0,2) for t in np.split(qkv,3,axis=-1)]
        score=q@k.transpose(0,2,1)/np.sqrt(np.float32(dh))
        mask=np.triu(np.ones(score.shape[-2:],dtype=bool),k=1)
        att=(softmax(np.where(mask,-np.inf,score),axis=-1)@vv).transpose(1,0,2).reshape(len(ids),width)
        x=x+linear(att,p+'attn.out_proj')
        y=norm(x,p+'norm2').reshape(len(ids),groups,n)
        m=p+'mixer.'
        ew=np.logaddexp(0,w[m+'edge_weights']); B=w[m+'B']
        if use_edges:
            # Every column of B has -1 at its tail and +1 at its head.
            flux=(y[...,v] - y[...,u])*ew
            graph=np.zeros_like(y)
            for i in range(len(u)):
                graph[...,u[i]]-=flux[...,i]
                graph[...,v[i]]+=flux[...,i]
        else:
            L=np.einsum('ve,ge,we->gvw',B,ew,B)
            graph=np.einsum('gvw,tgw->tgv',L,y)
        phases=w[m+'phase'].copy(); phases[:,0]=0; phases[:,-1]=0
        rotated=np.fft.irfft(np.fft.rfft(y,axis=-1)*np.exp(1j*phases),n=n,axis=-1)
        mixed=rotated-y-np.float32(0.1)*graph+w[m+'vertex_potential']*y
        x=x+linear(mixed.reshape(len(ids),width),m+'proj')*expit(w[m+'gate'])
        ff=linear(norm(x,p+'norm2'),p+'ff.0')
        ff=ff*np.float32(0.5)*(1+erf(ff/np.sqrt(np.float32(2))))
        x=x+linear(ff,p+'ff.2')
    return linear(norm(x,'norm'),'head')
rng=np.random.default_rng(731); maxabs=0; errors=[]; same=0; tokens=0
for _ in range(40):
    ids=rng.integers(0,len(chars),size=int(rng.integers(1,cfg['context']+1)))
    a,b=forward(ids,False),forward(ids,True)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    errors.append(float(np.linalg.norm(a-b)/np.linalg.norm(a))); maxabs=max(maxabs,float(np.max(np.abs(a-b))))
    tokens+=len(ids); same+=int(np.sum(a.argmax(axis=-1)==b.argmax(axis=-1)))
print(json.dumps({'backend':'NumPy on CPU, two forward transcriptions. No PyTorch replay.','checkpoint_sha256':hashlib.sha256(filename.read_bytes()).hexdigest(),
  'parameters':sum(a.size for k,a in w.items() if not k.endswith('.B')), 'saved_device':cfg['device'],'side':s,'width':width,'groups':groups,'layers':cfg['layers'],'heads':cfg['heads'],'context':cfg['context'],'vocab':len(chars),'cases':40,'tokens':tokens,'same_token_argmax':same,'max_abs_logit_diff':maxabs,'max_relative_l2_logit_diff':max(errors)},indent=2))
