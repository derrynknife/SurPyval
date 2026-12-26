import numpy as np,warnings,surpyval as sp,time; warnings.simplefilter("ignore")
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
for G,k in ((10,1),(300,2),(2000,1)):
  for s in (1,2):
    r=np.random.default_rng([9031,G,s]); g=np.repeat(np.arange(G),k); u=r.gamma(.5,2,60*G); u=u[r.random(u.size)<np.exp(-k*3*u)][:G]; x=3+r.exponential(1,G*k)/u[g]; z=r.normal(size=(G*k,2))
    for l in ("gamma","lognormal","inverse_gaussian","positive_stable"):
      for d in (sp.Exponential,sp.Weibull):
        t=time.time()
        try: m=FrailtyFitter.create(d,l).fit(x,Z=z,groups=g,tl=3.); a=(m.maximum,np.round(np.asarray(m.params)[[0,-1]],3).tolist())
        except Exception as e: a="REF "+str(e)[:40]
        print(G,s,l,d.name,"%.2f"%(time.time()-t),a,flush=True)
