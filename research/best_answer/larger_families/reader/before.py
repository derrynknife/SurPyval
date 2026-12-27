"""The label without and with the commit, on the fits of further.py where the note went over, and what is proven of the data."""
import sys,warnings,numpy as np,surpyval as sp
from surpyval.univariate.parametric.optimised_fit import OptimisedFitMixin as O
from surpyval.univariate.parametric._maximum_on_request import has_one
old=O._still_runs_off
for s in (10,64,120,230,254,296,474,620,65,15):
    r=np.random.default_rng([s,2404]); n=int(r.choice([4,8,12,24])); x=np.round((r.weibull(r.choice([.7,2,4]),n)+r.choice([0,1]))*10.**r.integers(-2,3),4)+1e-4; c=np.array([r.choice([-1,0,1,2],p=[(.7,.0,.3,0),(.25,.25,.25,.25),(.6,.2,.2,0),(.1,.6,.3,0)][s%4]) for _ in x]); X=np.c_[x,np.where(c==2,x*1.6,x)]; out=[]
    for f in (lambda *a:None,old):
        O._still_runs_off=f
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: m=sp.ExpoWeibull.fit(X,c=c); out.append((m.maximum,round(float(m.neg_ll()),9),[float("%.3g"%v) for v in m.params],[str(q.message)[:150] for q in w]))
            except Exception as e: out.append((type(e).__name__,str(e)[:150]))
    print(s,"proven to have one:",has_one(sp.ExpoWeibull,sp.SurpyvalData(X,c=c)),*out,sep="\n   ")
    O._still_runs_off=old
