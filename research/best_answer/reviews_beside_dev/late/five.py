import numpy as np,warnings,surpyval as sp
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
src=open("off.py").read(); exec(src[src.index("T0="):src.index("for si,")]); S={a[0]:a[1:] for a in sets}
def go(n,f):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: m=f(); print(n,m.maximum,"%.6f"%-m._neg_ll,["%.3g"%q for q in m.params],[str(w.message)[:75] for w in W])
        except Exception as e: print(n,"REF",str(e)[:80])
for nm,d,l,sc in (("issue","Weibull","inverse_gaussian",1.),("issue","Gamma","positive_stable",1.),("sim1","Gamma","inverse_gaussian",1.),("sim4","Weibull","gamma",1.),("sim4","Weibull","gamma",1e6),("sim4","Gamma","positive_stable",1.),("sim4","Gamma","lognormal",1e-6)):
    x,g,tl=S[nm]; go((nm,d,l,sc),lambda:FrailtyFitter.create(getattr(sp,d),l).fit(x*sc,groups=g,tl=tl*sc))
for s in range(120):
    r=np.random.default_rng([9050,s]); G=int(r.integers(4,15)); k=int(r.integers(1,4)); g=np.repeat(np.arange(G),k); th=r.choice([.5,1,2]); u=r.gamma(1/th,th,400*G); u=u[r.random(u.size)<np.exp(-k*u)][:G]
    if u.size<G: continue
    x=1+r.exponential(1,G*k)/u[g]; d=[sp.Exponential,sp.Weibull][s%2]; l=["gamma","inverse_gaussian","lognormal"][s%3]
    go((s,d.name,l),lambda:FrailtyFitter.create(d,l).fit(x,groups=g,tl=1.))
