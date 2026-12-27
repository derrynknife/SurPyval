"""The best share that fails at one age, by trying: every age, 4000 shares then a polish; weights W. Written from the definition, without the package."""
import numpy as np
from scipy.optimize import minimize_scalar
INF=np.inf
def step(lo,hi,c,tl,tr,W):
    """lo, hi: ages of a row; c 1 running past lo, -1 failed by hi, 2 between."""
    a=np.where(c==-1,tl,np.maximum(lo,tl)); b=np.where(c==1,tr,np.minimum(hi,tr)); best=-INF
    ages=np.unique(np.r_[a,b,tl,tr]); ages=ages[np.isfinite(ages)]
    for s in ages:
        def F(t,w): return np.where(t==INF,1.,np.where(t>=s,w,0.))
        def ll(w,rows=None):
            num=F(b,w)-F(a,w); den=F(tr,w)-F(tl,w)
            # next to nothing of the law in the window: its mass is at the end next to the step
            void=den<=0; aft=void&(tl>=s)&(a==tl); bef=void&(tr<s)&(b==tr); ok=aft|bef
            if np.any((num<=0)&~ok): return -INF
            with np.errstate(all="ignore"): return float(np.sum(W*np.where(ok,0,np.log(np.where(ok,1,num)/np.where(ok,1,den)))))
        g=np.linspace(1e-6,1-1e-9,400); v=[ll(w) for w in g]; i=int(np.argmax(v))
        if v[i]==-INF: continue
        r=minimize_scalar(lambda w:-ll(w),bounds=(g[max(i-1,0)],g[min(i+1,399)]),method="bounded",options=dict(xatol=1e-12)); best=max(best,v[i],-r.fun)
    return best
