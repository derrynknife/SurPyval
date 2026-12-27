"""model.res of a direct fit at the extremes: finite, and the inverse of the bends?"""
import numpy as np,surpyval as sp,warnings,time; warnings.simplefilter("ignore"); x=10*np.random.default_rng(1).weibull(1.5,30)+.1
for l in ("Weibull","Gumbel","GumbelLEV","Gompertz"):
    for k in (1,1e-9,1e9,1e-100,1e100,1e300,1e-300):
        try: m=getattr(sp,l).fit(x*k); r=m.res; print(l,k,m.optimizer,"jac",np.abs(r.jac).max() if "jac" in r else None,"finite",bool(np.all(np.isfinite(np.asarray(r.get("hess_inv",np.nan),float)))),"params",m.params)
        except Exception as e: print(l,k,type(e).__name__,str(e)[:100])
t=[]
for _ in range(20): a=time.time(); sp.Weibull.fit(x); t.append(time.time()-a)
print("ms",1e3*min(t))
