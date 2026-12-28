# tied repair fits (an item failed twice at one instant), and other data with no highest point; seeds 0.. fixed first
import warnings, time, sys, pickle; import numpy as np, surpyval as sp
from surpyval.recurrent import GeneralizedRenewal as GR, ARA
o={}; p=int(sys.argv[1])
for s in range(p*1000,p*1000+int(sys.argv[3])):
    r=np.random.default_rng([101,s]); k=int(r.integers(1,5)); u=10**r.uniform(-3,4); x=[];i=[];c=[]; b=r.choice([.8,1.5,3.]); q=r.choice([0,.05,.3,1.])
    for j in range(k):
        n=int(r.integers(2,8)); t=0.
        for m in range(n):
            v=q*t; g=(v**b+r.exponential())**(1/b)-v+1e-3; t=round(t+g,3); x.append(t); i.append(j); c.append(0)
            if j==0 and m==s%2: x.append(t); i.append(j); c.append(0)
        if r.random()<.7: x.append(round(t+r.uniform(.05,1.5),3)); i.append(j); c.append(1)
    x=np.array(x)*u
    for nm in("Weibull","LogNormal","Gamma","Rayleigh"):
        for mod,F,kw in(("K1",GR,dict(kijima="i")),("K2",GR,dict(kijima="ii")),("ARA",ARA,{})):
            t0=time.time()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    m=F.fit(x,i=i,c=c,dist=getattr(sp,nm),**kw); th=np.r_[m._neg_ll_params if hasattr(m,"_neg_ll_params") else [], ]
                    q0=getattr(m,"q",None); q0=1-m.rho if q0 is None and False else (m.q if q0 is not None else m.rho); P=np.r_[q0,m.model.params]; L=float(m._neg_ll(P)); near=[]
                    rg=np.random.default_rng(1)
                    for h in(1e-3,1e-2):
                        for _ in range(60):
                            z=rg.normal(size=P.size); z/=np.linalg.norm(z); Q=P*np.exp(h*z); 
                            if mod=="ARA": Q[0]=min(Q[0],1)
                            near.append(float(m._neg_ll(Q)))
                    v=(L,str(m.maximum),P.tolist(),float(np.nanmin(near)-L))
                except Exception as e: v=type(e).__name__+": "+str(e)[:110]
            o[s,nm,mod]=(v,time.time()-t0)
pickle.dump(o,open(sys.argv[2],"wb"))
