import numpy as np, warnings; warnings.simplefilter("ignore")
from ref import *
import surpyval as sp
# formula against the package's likelihood
r=np.random.default_rng(1); bad=0;m=0
for i in range(300):
    kind=int(r.integers(1,64)); 
    if not kind&15: continue
    R=rows(r,kind,5); s,e,tl,tr,w,x=R
    c=np.where(x,0,np.where((e==tr),1,np.where((s==tl),-1,2)))
    X=np.c_[np.where(c==-1,e,s),np.where(c==1,s,e)]
    try: d=sp.SurpyvalData(x=X if (c==2).any() else X[:,0],c=c,n=w.astype(int),t=np.c_[tl,tr])
    except Exception as ex: continue
    for _ in range(4):
        a,b=np.sort(r.uniform(-3,14,2)); v=L(R,a,b); p=-sp.Uniform._neg_ll_func(d,a,b,0.,0.,1.)
        m+=1
        if np.isfinite(v) and abs(v-p)>1e-8: bad+=1; print(kind,v,p,a,b,[z.tolist() for z in R])
print("formula",m,"bad",bad)
