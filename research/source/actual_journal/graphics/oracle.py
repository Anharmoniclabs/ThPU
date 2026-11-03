"""Independent reference using finite-difference stencils and a sparse solve."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

def frames_and_reference():
    side=64
    rng=np.random.default_rng(83)
    frames=rng.integers(16,215,(2,side,side),dtype=np.uint8)
    frames[0,1:9,3:14]=240
    frames[1,40:53,47:55]=250
    cycle=2*np.eye(side)-np.roll(np.eye(side),1,axis=0)-np.roll(np.eye(side),-1,axis=0)
    L=sparse.kronsum(sparse.csc_matrix(cycle),sparse.csc_matrix(cycle),format="csc")
    factor=splu(L+0.5*sparse.eye(side*side,format='csc'))
    solved=factor.solve(.5*frames.reshape(2,-1).T).T.reshape(frames.shape)
    return frames,np.rint(solved).clip(0,255).astype('uint8')
