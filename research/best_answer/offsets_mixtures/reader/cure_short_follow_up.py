import surpyval as sp,numpy as np,warnings,collections
C=collections.Counter(); rng=np.random.default_rng(18)
def first(d): return {"LogNormal":"mu","Gamma":"beta","Weibull":"alpha","LogLogistic":"alpha","Exponential":"failure_rate"}[d.name]
import sys
import time; t0=time.time(); rng=np.random.default_rng([18,int(sys.argv[1])])
for s in range(60):
    if time.time()-t0>70: break
    n=60; g=(rng.random(n)<.5).astype(float)[:,None]; T=10*rng.weibull(2.,n)*np.exp(.4*g[:,0]); end=rng.choice([6.,9.,14.]); x=np.minimum(T,end); c=(T>end).astype(int)
    for d in (sp.LogNormal,sp.Weibull,sp.LogLogistic,sp.Exponential,sp.Gamma):
        for cov in ({},{first(d):[0]}):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try: m=sp.MixtureCure(d,covariates=cov).fit(x,g,c=c); C[d.name,"group on life" if cov else "none",m.maximum]+=1
                except Exception as e: C[d.name,"group on life" if cov else "none",type(e).__name__+": "+str(e)[:95]]+=1
for k,v in sorted(C.items()): print(v,k)
