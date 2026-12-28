"""The quick bounds on the grid of the package beside a finer one."""
import sys,warnings;warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, collections
from surpyval.univariate.parametric import _beta4_region as B
i,k=int(sys.argv[1]),int(sys.argv[2]);C=collections.Counter();worst=0
for s in range(i,240,k):
    r=np.random.default_rng([77,s]);n=int(r.choice([25,40,60,100,200]));x=2+8*r.beta(*10**r.uniform(0.08,.9,2),n)
    try:m=sp.Beta4.fit(x)
    except Exception:continue
    if m.maximum=="no finite maximum":C["none"]+=1;continue
    m._lr_searches()._lr_ridges();c=float(r.choice([1.,2.7,3.84,6.63]));q=np.quantile(x,[.1,.5,.9])
    res=[]
    for g,t in((40,24),(110,70)):
        B._GRID,B._TURNS=g,t;m.__dict__.pop("_lr_beta4_regions",None)
        res.append(np.vstack([B.extremes(m,"sf",q,c,(True,True)),B.extremes(m,"qf",[.05,.5],c,(True,True)),B.extremes(m,"param",[0,1,2,3],c,(True,True))]))
    a,b=res;both=np.isfinite(a)&np.isfinite(b)
    C["both"]+=int(both.sum());C["fine alone"]+=int((np.isfinite(b)&~np.isfinite(a)).sum());C["coarse alone"]+=int((np.isfinite(a)&~np.isfinite(b)).sum())
    if both.any(): 
        d=np.abs(a-b)[both].max();worst=max(worst,d)
        if d>1e-7: print("DIFF",s,n,c,a.tolist(),b.tolist(),flush=True)
print(dict(C),worst)
