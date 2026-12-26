import time,warnings,numpy as np,surpyval as sp
from collections import Counter
from own import PH; from gen import make
from surpyval.univariate.regression.proportional_hazards import _profile_cover as V
warnings.simplefilter("ignore"); np.seterr(all="ignore"); rng=np.random.default_rng(9); C=Counter(); bad=[]; t0=time.time(); ts=[]
while time.time()-t0<70:
    xl,xr,c,tl,Z,n,e=make(rng,True,1,2); n=np.minimum(n,7)
    try: m=sp.IntervalCoxPH.fit(np.column_stack([xl,xr]),Z,c=c,n=n,tl=tl)
    except ValueError: continue
    if np.isnan(m.beta).any(): continue
    a=time.time(); q=V.check(m) if m.maximum in("not proven","verified") and rng.random()<(1 if m.maximum=="not proven" else .2) else None
    if q is None: continue
    ts.append(time.time()-a); C[m.maximum,q.gap is not None,q.why[:30]]+=1; o=PH(xl,xr,c,tl,e,n,Z,1); v,p=o.best(rng,8,m.beta)
    if q.gap is not None and v>q.value+q.gap+1e-7*(1+abs(v)): bad.append((v,q,xl.tolist(),xr.tolist(),c.tolist(),tl.tolist(),Z.tolist(),n.tolist()))
    if m.log_likelihood<max(v,q.value)-1e-4: C["fit below a better point",m.maximum]+=1
print("cover, two covariates",{str(k):v for k,v in C.items()},"bad",len(bad),"max s",max(ts)); [print(b) for b in bad[:2]]
