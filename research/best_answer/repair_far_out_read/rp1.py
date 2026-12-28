# repair fits, seeds 0.. fixed first: lives x models; label, value, time
import warnings, time, sys, pickle
import numpy as np, surpyval as sp
from surpyval.recurrent import GeneralizedRenewal as GR, ARA, GeneralizedOneRenewal as G1
o={}; p=int(sys.argv[1]); L=["Weibull","Exponential","Gamma","LogNormal","LogLogistic","Logistic","Normal","Gumbel"]
for s in range(p*1000,p*1000+int(sys.argv[3])):
    r=np.random.default_rng([99,s]); k=int(r.integers(1,7)); u=10**r.uniform(-1,3); x=[];i=[];c=[]; few=s%4==0; b=r.choice([.8,1.,2.,3.]); q=r.choice([0,.3,1,2.])
    for j in range(k):
        n=1 if few else int(r.integers(1,8)); t=0.;v=0.
        for m in range(n):
            g=(v**b+r.exponential())**(1/b)-v+1e-3; t+=g; v=v+q*g if False else q*t; x.append(t*u); i.append(j); c.append(0)
        if r.random()<.7 or few: x.append((t+r.uniform(.05,2))*u); i.append(j); c.append(1)
    if few and s%8==0 and k>1: x+= [1.3*u]; i+=[k]; c+=[1]
    for nm in L:
        D=getattr(sp,nm)
        for mod,F,kw in(("K1",GR,dict(kijima="i")),("K2",GR,dict(kijima="ii")),("ARA",ARA,{})):
            if mod=="K2" and s%3: continue
            t0=time.time()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try: m=F.fit(x,i=i,c=c,dist=D,**kw); v=(float(m.neg_ll()) if callable(getattr(m,"neg_ll",None)) else float(m._neg_ll),str(m.maximum),[float(z) for z in np.ravel(np.r_[getattr(m,"q",getattr(m,"rho",np.nan)),m.model.params if hasattr(m.model,"params") else np.nan])],[str(z.message)[:170] for z in w])
                except Exception as e: v=type(e).__name__+": "+str(e)[:150]
            o[s,nm,mod]=(v,time.time()-t0)
    pickle.dump(o,open(sys.argv[2],"wb"))
