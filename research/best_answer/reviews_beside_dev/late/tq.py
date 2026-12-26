import numpy as np,warnings,surpyval as sp,time; warnings.simplefilter("ignore")
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
for G,k in ((250,2),(1000,2),(2400,2),(50,90)):
    r=np.random.default_rng([9130,G]); g=np.repeat(np.arange(G),k); tl=(r.random(G*k)<.5)*3.; x=tl+10*r.exponential(1,G*k)**.7; Z=r.normal(size=(G*k,2))
    for l in ("gamma","lognormal","inverse_gaussian","positive_stable"):
        t=time.time(); m=FrailtyFitter.create(sp.Weibull,l).fit(x,Z=Z,groups=g,tl=tl); print(G*k,l,"%.2f"%(time.time()-t),m.theta==0,m.maximum,flush=True)
