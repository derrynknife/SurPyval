"""The commit on a large variance: estimates and labels as before; the warning counted once, also in bootstrap bounds."""
import numpy as np,warnings,surpyval as sp,collections
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
for s in range(6):
    r=np.random.default_rng([9010,s]); G=[4,10,3,8,5,20][s]; k=[8,2,10,1,4,3][s]; g=np.repeat(np.arange(G),k); x=np.exp(np.repeat(r.normal(size=G)*[9,1,20,2,5,1][s],k))*r.weibull(1.5,G*k); Z=r.normal(size=(G*k,1)); e=np.where(np.arange(G*k)%2,"a","b")
    F={"W "+f:(lambda f=f:FrailtyFitter.create(sp.Weibull,f).fit(x,groups=g)) for f in ("gamma","lognormal","inverse_gaussian","positive_stable")}
    F|={"C "+f:(lambda f=f:sp.CoxFrailty.fit(x,Z,groups=g,family=f)) for f in ("gamma","lognormal","inverse_gaussian","positive_stable")}
    F|={"mix":lambda:sp.CoxMixedEffects.fit(x,Z,groups=g),"CR":lambda:sp.CompetingRisksFrailty.fit(x,None,e,groups=g)}
    for n,f in F.items():
        for boot in (0,1):
            if boot and (s not in(0,2) or n not in("W gamma","C lognormal")): continue
            with warnings.catch_warnings(record=True) as W:
                warnings.simplefilter("always")
                try: m=f(); v=repr((np.asarray(m.params).tolist(),m.maximum,m._neg_ll)) ; W.clear() if boot else 0; v=repr(m.param_cb("theta",method="bootstrap",n_boot=25,random_state=1).tolist()) if boot else v
                except Exception as ex: v=type(ex).__name__+str(ex)[:80]
            print(s,n,"boot" if boot else "",v,"#",sum("very large" in str(w.message) for w in W),len(W),flush=True)
