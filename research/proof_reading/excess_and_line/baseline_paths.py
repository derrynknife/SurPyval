# "More baselines": (i) to (iii) along each path of RIDGE_PATHS, by the package's own hf and Hf at growing concentration
import numpy as np, warnings; warnings.simplefilter("ignore")
import surpyval as sp
from surpyval.univariate.regression.additive_hazards._ridge import RIDGE_PATHS
from surpyval.univariate.regression._prediction import baseline_kind
seen=set()
for nm in dir(sp):
    d=getattr(sp,nm)
    try: k=baseline_kind(d)
    except Exception: continue
    if k in RIDGE_PATHS and k not in seen and hasattr(d,"hf"):
        seen.add(k); p=RIDGE_PATHS[k]; A=.4 if k=="Beta" else 2.; out=[]
        for eps in (.1,.03):
            q=p.params(A,eps); q=q if isinstance(q,tuple) else tuple(q)
            r=np.array([1.2,1.5])*A; b=np.array([.7])*A
            h,H=d.hf(r,*q),d.Hf(r,*q); hb=d.hf(b,*q)[0]; HA=d.Hf(np.array([A]),*q)[0]
            out.append("H(A) %.3f h(before) %.1e r h/H %s"%(HA,hb,np.round(r*h/H,2)))
        print(k,"|",out[1])
print("not seen",set(RIDGE_PATHS)-seen)
