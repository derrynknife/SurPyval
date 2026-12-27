"""Time where a baseline runs off among many covariates. Seeds 0..5 fixed."""
import time,re,warnings,numpy as np,surpyval as sp
from surpyval.utils.no_maximum import fit_anyway
for p in (6,14):
  for s in range(6):
    r=np.random.default_rng([2122,p,s]); n=60; Z=r.normal(size=(n,p)); g=r.integers(0,2,n); tl=10.*(1+g); x=tl*1.1; x[::10]=tl[::10]*100; Z[:,0]=g
    if s%2: Z[:,1]=np.where(x>200,5,0)+r.normal(size=n)*.1
    for f in (sp.PO(sp.LogLogistic),sp.AFT(sp.LogLogistic),sp.PO(sp.Gamma)):
        t=time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                with fit_anyway(): m=f.fit(x,Z=Z,tl=tl); v=m.maximum
            except Exception as e: v=type(e).__name__
        print(p,s,f._repr_name(),v,re.findall(r"\(s\) (\[[^\]]*\])"," ".join(str(a.message) for a in w))[:1],"%.1f s"%(time.time()-t),flush=True)
