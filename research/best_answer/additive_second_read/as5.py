# the test's own data, then 1,500 fits like it (6-15 units in windows): used, and what the shorter polish loses
import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, sys, pickle, time
sys.path.insert(0,"surpyval/tests/univariate/regression")
import surpyval.univariate.regression.additive_hazards.additive_hazards_fitter as A
from surpyval.tests.univariate.regression.test_additive_second_search import LEVEL
real=A._steps_after; hit=[0]; calls=[0]
def short(res):
    v=real(res); calls[0]+=1; hit[0]+= v is not None; return v
A._steps_after=short; sp.AH(sp.Rayleigh).fit(**LEVEL); print("LEVEL: asked",calls,"short",hit,flush=True)
O=[]; end=time.time()+1000; tried=0
for s in range(10**6):
    if time.time()>end: break
    r=np.random.default_rng([108,s]); n=int(r.integers(6,16)); q=int(r.integers(1,4)); Z=r.integers(0,2,(n,q)).astype(float); k=10**r.uniform(0,3)
    x=k*r.weibull(r.choice([.6,1.,2.]),n)+1e-3*k; d=dict(c=(r.random(n)<.4).astype(int),tl=x*r.uniform(0,.95,n))
    if s%2: d["tr"]=x*r.uniform(1.05,4,n)
    for nm in("Rayleigh","Weibull","Gompertz"):
        def fit():
            t=time.time()
            try: m=sp.AH(getattr(sp,nm)).fit(x,Z=Z,**d); return float(m.neg_ll()),str(m.maximum),time.time()-t
            except Exception as e: return repr(e)[:90],"",time.time()-t
        hit[0]=0; A._steps_after=short; a=fit(); tried+=1
        if hit[0]: A._steps_after=lambda res:None; O.append((s,nm,n,q,s%2,hit[0],a,fit()))
    pickle.dump((tried,O),open("../as5_0.pkl","wb"))
