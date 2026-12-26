# a Uniform seen through a window: is a "proven" fit by spacings beaten?
import numpy as np,surpyval as sp,warnings,sys,collections
from fractions import Fraction as Fr
warnings.simplefilter("ignore"); np.seterr(all="ignore"); rng=np.random.default_rng(77); C=collections.Counter(); w=(0,)
def own(a,b,u,n,tl,tr):
    lo,hi=max(a,tl),min(b,tr); W=hi-lo; e=np.r_[lo,u,hi]; d=np.diff(e)
    return -np.inf if np.any(d<=0) else float(np.sum(np.log(d/W))-(n.sum()-len(u))*np.log(W))
def pk(p,u,n,tl,tr): return -float(sp.Uniform.neg_mean_D(u,np.zeros(len(u)),n,tl,tr,*p))*n.sum()
off=0
for q in range(250):
    k=int(rng.integers(2,6)); u=np.unique(np.round(rng.uniform(1,7,k),1)); 
    if len(u)<2: continue
    n=np.where(rng.random(len(u))<.4,rng.integers(1,5,len(u)),1).astype(float); tl,tr=[(.5,np.inf),(-np.inf,8.),(.5,8.)][q%3]
    try: m=sp.Uniform.fit(u,n=n.astype(int),how="MPS",tl=tl if np.isfinite(tl) else None,tr=tr if np.isfinite(tr) else None); st=m.maximum_check().status if hasattr(m,"maximum_check") else getattr(m,"maximum","?")
    except Exception as e: C[type(e).__name__]+=1; continue
    f=own(*m.params,u,n,tl,tr); off=max(off,abs(f-pk(m.params,u,n,tl,tr))); r=u[-1]-u[0]
    best=max(((own(a,b,u,n,tl,tr),a,b) for a in np.r_[u[0]-r*np.geomspace(1e-3,30,120),tl if tl>-9 else u[0]-r] for b in np.r_[u[-1]+r*np.geomspace(1e-3,30,120),tr if tr<99 else u[-1]+r]),key=lambda z:z[0])
    by=best[0]-f; C[st,"beaten" if by>1e-6 else "not beaten"]+=1
    if st=="proven" and by>w[0]: w=(by,u.tolist(),n.tolist(),tl,tr,m.params.tolist(),best,pk(best[1:],u,n,tl,tr)-pk(m.params,u,n,tl,tr))
print(sp.Uniform.support,dict(C),"own measure against the package's",off,"\n",w)
