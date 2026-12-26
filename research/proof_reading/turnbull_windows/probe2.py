import numpy as np
from surpyval.univariate.nonparametric._npmle_proof import Rows
from surpyval.univariate.nonparametric._window_ceiling import Windows
rows = Rows(np.array([3,2,1,0]), np.array([3,3,2,1]), np.array([1,1,0,0]), np.array([3,3,3,2]), np.array([6.,7,4,2]), 4)
pr = Windows(rows); low = np.array([.25,0,.25,.5]); hi = np.array([0,8/36,1/36,.75])
out=[]
for s in np.linspace(0,1,41):   # boxes from the lower peak towards the higher
    w=np.array([pr.V@low, pr.V@(low+s*(hi-low))]); l,u=w.min(0)*.999,np.minimum(w.max(0)*1.001,1)
    r=pr.rise(l,u,low,pr.value(low)); best=max(pr.value(low+t*(hi-low)) for t in np.linspace(0,s,60))-pr.value(low)
    if r is not None: out.append((round(float(s),3), r>=best-1e-9))
print("two peaks: settled boxes", len(out), "false:", sum(not b for _,b in out))
