import numpy as np,surpyval as sp,warnings,time
warnings.simplefilter('ignore'); import surpyval.univariate.parametric._maximum_exists as M
import inspect
P=sp.PromotionTime(sp.Weibull); T=time.time(); n=k=0; ex=[]
orig=None
from surpyval.univariate.parametric.fitters import promotion_time_proof as pp
calls=[]
for mod in (M,pp):
    if hasattr(mod,'weibull_has_none'):
        o=mod.weibull_has_none
        def w(*a,o=o,**q):
            r=o(*a,**q); calls.append(r); return r
        mod.weibull_has_none=w
for s in range(4000):
    if time.time()-T>45: break
    r=np.random.default_rng([31,s]); N=int(r.choice([4,8,20])); x=np.round(10*np.concatenate([r.weibull(.7,N//2),1+r.weibull(5,N-N//2)]),2)+.01; e=np.quantile(x,r.uniform(.5,1)); c=(x>e)*1; tot=globals().get("tot",0)+len(calls); calls.clear()
    try: m=P.fit(np.minimum(x,e),c=c); lab=m.maximum
    except ValueError: lab='refused'
    n+=1
    if calls and calls[-1] is False: k+=1; ex.append((s,lab))
print("calls",tot+len(calls),n,'asked and False:',k,ex[:8])
