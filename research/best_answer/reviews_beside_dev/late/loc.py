import numpy as np,warnings,surpyval as sp
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
# samples where every group entered late: what labels, and what a local maximum says
src=open("tm.py").read(); K=0
import collections; C=collections.Counter()
for s in range(120):
    r=np.random.default_rng([9050,s]); G=int(r.integers(4,15)); k=int(r.integers(1,4)); g=np.repeat(np.arange(G),k); th=r.choice([.5,1,2]); u=r.gamma(1/th,th,400*G); u=u[r.random(u.size)<np.exp(-k*u)][:G]
    if u.size<G: continue
    x=1+r.exponential(1,G*k)/u[g]
    d=[sp.Exponential,sp.Weibull][s%2]; l=["gamma","inverse_gaussian","lognormal"][s%3]
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always"); m=FrailtyFitter.create(d,l).fit(x,groups=g,tl=1.)
    C[d.name,l,m.maximum]+=1
    if m.maximum=="local maximum" and K<3:
        K+=1; print(s,d.name,l,m.params,-m._neg_ll,"exists",m.maximum_exists); print([str(w.message) for w in W]); print(str(m)[-330:]); print(str(m.maximum_check())[:900])
        try: m.param_cb("theta",method="lr")
        except Exception as e: print("lr:",e)
for c in sorted(C.items()): print(*c)
