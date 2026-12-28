import time,warnings,numpy as np,surpyval as sp
for nm in ("ExpoWeibull","GeneralizedGamma"):
    for m,iv in ((5000,0),(20000,0),(50000,0),(10000,.2),(20000,.2),(3000,.6)):
        r=np.random.default_rng([95,m]); x=10*r.weibull(1.5,m)**.8; lo,hi=x.copy(),x.copy(); q=r.uniform(size=m); s=q<iv; lo[s]*=.8; hi[s]*=1.3; c=q>.85; hi[c]=np.inf
        t=time.time()
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always"); M=getattr(sp,nm).fit(xl=lo,xr=hi,solve=True)
        print(nm,m,iv,M.maximum,M.maximum_gap,"%.1f s"%(time.time()-t),[str(w.message)[:260] for w in W],flush=True)
