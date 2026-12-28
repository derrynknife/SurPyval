# additive hazards beside 04c5c2faa: larger samples, up to 4 covariates, six families, windows. seeds first
import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, sys, pickle, time
o={}; p=int(sys.argv[2])
for s in range(p,int(sys.argv[3]),2):
    r=np.random.default_rng([104,s]); n=int(r.choice([8,15,30,80,200])); q=int(r.integers(1,5)); Z=np.round(r.uniform(0,2,(n,q)) if s%3 else r.integers(0,2,(n,q)).astype(float),2); k=10**r.uniform(-1,3); x=k*r.weibull(r.choice([.7,1.2,2.5]),n)/(1+Z@r.uniform(0,.8,q))+1e-3*k; d={}
    if s%4==1: d=dict(tl=x*r.uniform(0,.8,n))
    if s%4==2: d=dict(tl=x*r.uniform(0,.8,n),tr=x*r.uniform(1.05,4,n))
    d["c"]=(r.random(n)<r.choice([0,.3])).astype(int)
    if s%4==3: x=np.c_[x,x*r.uniform(1.05,1.5,n)]; d["c"]=np.full(n,2)
    if s%6==0: d["fixed"]={"coef_0":float(.3/k)}
    for nm in("Weibull","Gompertz","Rayleigh","LogNormal","Gamma","Exponential"):
        t=time.time()
        try: m=sp.AH(getattr(sp,nm)).fit(x,Z=Z,**d); v=(float(m.neg_ll()),str(m.maximum),np.asarray(m.params).tolist())
        except Exception as e: v=repr(e)[:90]
        o[s,nm]=(v,time.time()-t,n,q)
pickle.dump(o,open(sys.argv[1],"wb"))
