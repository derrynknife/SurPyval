import numpy as np,warnings,surpyval as sp
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
src=open("off.py").read(); exec(src[src.index("T0="):src.index("for si,")])
for nm,x,g,tl in sets:
    for d in (sp.Rayleigh,sp.ExpoWeibull,sp.LogLogistic,sp.Gompertz):
        for l in ("gamma","inverse_gaussian"):
            with warnings.catch_warnings(record=True) as W:
                warnings.simplefilter("always")
                try: m=FrailtyFitter.create(d,l).fit(x,groups=g,tl=tl); H=np.min(d.Hf(tl,*m.dist_params)); print(nm,d.name,l,m.maximum,"H %.3g"%H,np.round(m.params,4),"SAID" if any("ran off to ever" in str(w.message) for w in W) else "")
                except Exception as e: print(nm,d.name,l,"REF",str(e)[:60])
