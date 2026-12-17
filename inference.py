from pathlib import Path
import numpy as np
def scores(image,path):
    with np.load(path,allow_pickle=False) as z:
        w=[z[k] for k in z.files]
    x=np.asarray(image,dtype=np.float32).reshape(1,28,28)/255
    if len(w)==8:
        for i in [0,2]:
            patches=np.lib.stride_tricks.sliding_window_view(np.pad(x,((0,0),(1,1),(1,1))),(3,3),axis=(1,2))
            x=np.einsum('chwij,ocij->ohw',patches,w[i],optimize=True)+w[i+1][:,None,None]
            a,b,c=x.shape
            x=np.maximum(x.reshape(a,b//2,2,c//2,2).max((2,4)),0)
        w=w[4:]
    x=x.ravel()
    for i in range(0,len(w),2):
        x=w[i]@x+w[i+1]
        if i<len(w)-2:x=x.clip(min=0)
    exp=np.exp(x-x.max())
    return exp/exp.sum()
