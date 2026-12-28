# additive hazards with a coefficient that truly runs off: every unit of one group was found failed at its inspection. Seeds 0-39.
import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, sys, pickle, time
o={}
for s in range(40):
    r=np.random.default_rng([95,s]); n=int(r.choice([8,14,30])); g=np.r_[np.ones(n//2),np.zeros(n-n//2)]; k=10**r.uniform(-1,3); x=k*r.weibull(1.3,n)+.05*k; c=np.where(g==1,-1,r.choice([0,1,-1],n)); c[-3:]=0
    Z=np.c_[g,r.normal(size=n).round(2)*.1/k] if s%2 else g[:,None]; d={}
    if s%3==0: d=dict(tr=np.full(n,x.max()*3),tl=np.zeros(n))
    if s%3==0: Z=Z  # (in a window the run off needs not be)
    for nm in("Gompertz","Weibull","Exponential","LogNormal"):
        t=time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: q=sp.AH(getattr(sp,nm)).fit(x,Z=Z,c=c,**d); v=(float(q.neg_ll()),str(q.maximum),np.asarray(q.params)[2-(nm=="Exponential"):].tolist(),any("without bound" in str(z.message) for z in w))
            except Exception as e: v=repr(e)[:130]
        o[s,nm]=(v,time.time()-t)
pickle.dump(o,open(sys.argv[1],"wb"))
