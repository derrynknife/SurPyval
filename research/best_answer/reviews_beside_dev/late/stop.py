import numpy as np,warnings,surpyval as sp; from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter; from scipy.optimize import minimize
warnings.simplefilter("ignore"); print(sp.__version__)
def ll(F,m,q): return -float(F._neg_ll_of(np.asarray(q,float),m._fit_data,0)) if hasattr(F,"_neg_ll_of") else np.nan
for tl in (10.,None):
  for N in (500,1000,2000,4000,8000,16000):
    for G in (2,5):
      out=[]
      for s in range(6):
        r=np.random.default_rng(s); g=np.repeat(np.arange(G),N); x=(tl or 0)+r.exponential(10,G*N)
        k={} if tl is None else dict(tl=tl)
        F=FrailtyFitter.create(sp.Exponential,"gamma"); m=F.fit(x,groups=g,**k)
        near=(G*N)/np.sum(x-(tl or 0)); b=max(ll(F,m,[c*near,t]) for c in (.95,1,1.05) for t in (1e-10,1e-6)); b=max(b,ll(F,m,[near,1e-9]))
        out.append("%d:%.3g/%.1g %s %+.3f"%(s,m.params[0],m.params[1],m.maximum[:5],b+m._neg_ll))
      print("tl",tl,"G",G,"N",N,"|".join(out),flush=True)
