"""Test coordinate-map dependence of the implicit Green/Woodbury solver."""
import json
import numpy as np
from scipy.sparse.linalg import splu
from warp_torus_defects import edits,sparse_operator
from warp_green_implicit import implicit_green_solver

out=[]
for side in (16,32):
 for seed in (37,71,101):
  edit_rng,rhs_rng,perm_rng=map(np.random.default_rng,
                               np.random.SeedSequence(seed).spawn(3))
  k=64
  n=side*side
  changes=edits(side,k,edit_rng)
  rhs=rhs_rng.normal(size=(n,4))+1j*rhs_rng.normal(size=(n,4))
  perm=perm_rng.permutation(n); inverse=np.argsort(perm)
  original=sparse_operator(side,.5,changes)
  ref=splu(original.astype(complex)).solve(rhs)
  solve=implicit_green_solver(side,.5,changes)
  normal=solve(rhs)
  rel=lambda x,y:float(np.linalg.norm(x-y)/np.linalg.norm(y))
  observed_rhs=rhs[perm]
  oracle=solve(observed_rhs[inverse])[perm]
  relabeled=changes.copy();relabeled[:,:2]=inverse[changes[:,:2]]
  wrong=implicit_green_solver(side,.5,relabeled)(observed_rhs)
  out.append({'side':side,'vertices':n,'seed':seed,'defects':k,
    'direct_error':rel(normal,ref),'known_map_error':rel(oracle,ref[perm]),
    'blind_map_error':rel(wrong,ref[perm])})
  assert max(out[-1]['direct_error'],out[-1]['known_map_error'])<1e-10
  assert out[-1]['blind_map_error']>1e-3
print(json.dumps(out,indent=2))
open('/mnt/data/torus_lab/geometry_results.json','w').write(json.dumps(out,indent=2)+'\n')
