import warnings,time,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); r=np.random.default_rng(4); h=[]
for s in range(60):
    n=40; Z=r.normal(size=(n,2)); x=np.ceil(r.exponential(np.exp(-Z[:,0]*.5))*8); c=(r.random(n)<.2).astype(int); m=sp.CoxPH.fit(x,Z,c=c,strata=np.arange(n)%2 if s%2 else None); h.append(m.cb([3.,9.],Z=[.2,.1],stratum=1 if s%2 else None).tolist())
import hashlib; print("unweighted",hashlib.md5(repr(h).encode()).hexdigest())
for n in (2000,100000):
    Z=r.normal(size=(n,3)); x=r.exponential(np.exp(-Z[:,0]*.5)); w=np.exp(r.normal(size=n)); m=sp.CoxPH.fit(x,Z,c=(r.random(n)<.3).astype(int),w=w); t=time.time(); b=m.cb([.5,1.],Z=[0,0,0]); print(n,"cb first",round(time.time()-t,2),b.ravel().round(5))
