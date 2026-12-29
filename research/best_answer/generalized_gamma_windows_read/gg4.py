# subclass, weights, a verified peak next to laws, bootstrap time and counts, bounds of a local maximum
import time,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); print(sp.__file__)
class Mine(type(sp.GeneralizedGamma)): pass
x=[4,7,9,12,15,21,8,10.]; c=[0,0,1,0,1,0,0,1]
for nm in("GeneralizedGamma","Mine"):
    t=time.time()
    try: m=Mine(nm).fit(x,c,tr=30.); print("subclass",nm,m.params,-m.neg_ll(),m.maximum,"%.1f s"%(time.time()-t))
    except Exception as e: print(nm,type(e).__name__,str(e)[:100])
r=np.random.default_rng([152,0]); 
for name,n,tr,tl in(("15",15,14.,None),("40",40,20.,1.)):
    y=10*r.weibull(1.5,300); y=y[(y<tr)&(y>(tl or 0))][:n]; t=time.time(); m=sp.GeneralizedGamma.fit(y,tr=tr,tl=tl); t1=time.time(); 
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); b=m.bootstrap(25,random_state=1)
    print("n",name,m.maximum,-m.neg_ll(),"fit %.1f s"%(t1-t),"25 refits %.1f s"%(time.time()-t1),dict(kept=len(b),failed=b.failed,no_max=b.no_maximum,unverified=b.unverified,no_estimate=b.no_estimate),flush=True)
