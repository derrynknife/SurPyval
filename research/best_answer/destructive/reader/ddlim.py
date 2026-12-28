"""_at_threshold at the limit, against what the laws tend to, thresholds and sigmas far out, all resolvable laws"""
import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore"); np.seterr(all="ignore")
from surpyval.degradation.destructive import DestructiveDegradationModel as M
bad=0;n=0
for d in (sp.Weibull,sp.LogLogistic,sp.Gamma,sp.InverseGaussian):
    for sg in 10.**np.arange(-6,9,1.):
        for th in 10.**np.arange(-12,13,1.):
            for di in("decreasing","increasing"):
                m=M(distribution=d,transform="linear",direction=di,beta=np.array([10.,-1.]),sigma=sg,threshold=th,data=None,neg_ll=np.nan)
                sf,ff,H=m.sf([11.])[0],m.ff([11.])[0],m.Hf([11.])[0]; want=0. if di=="decreasing" else 1.; n+=1
                if sf!=want or ff!=1-want or H!=(np.inf if want==0 else 0.):
                    bad+=1
                    if bad<25: print(d.name,"sigma",sg,"thr",th,di,"sf",sf,"ff",ff,"Hf",H,"ff(thr,1e-300)",d.ff(th,1e-300,sg))
print(n,"wrong",bad)
for d in (sp.Weibull,sp.LogLogistic,sp.Gamma,sp.InverseGaussian):
    for th in (0.,-1.):
        for di in("decreasing","increasing"):
            m=M(distribution=d,transform="linear",direction=di,beta=np.array([10.,-1.]),sigma=2.,threshold=th,data=None,neg_ll=np.nan); print(d.name,th,di,m.sf([1.,11.]),m.qf(.5))
import surpyval
for nm in dir(sp):
    d=getattr(sp,nm); b=getattr(d,"bounds",None)
    try:
        if b and len(b)==2 and b[0][0]==0: print(nm,b,d.ff(3.,1e-300,2.),d.ff(3.,1e-8,2.))
    except Exception as e: print(nm,type(e).__name__)
