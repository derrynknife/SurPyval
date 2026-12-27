import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore")
r=np.random.default_rng([9961,1]); n=24; Z=r.normal(size=(n,2)); x=np.exp(1+Z@[.4,-.3]+.5*r.normal(size=n)); i=np.arange(n)
for L in (sp.LogNormalAFT,sp.AFT(sp.LogLogistic)):
    for nm,(a,k) in {"1e9":(x,dict(n=np.where(i==0,10**9,1))),"1e6":(x,dict(n=np.where(i==0,10**6,1))),"1e3":(x,dict(n=np.where(i==0,1000,1))),"e300":(x*10.**np.where(i%2,299,-299),{}),"e60":(x*10.**np.where(i%2,60,-60),{})}.items():
        for h in ("MLE","MOM","MPS"):
            try: m=L.fit(a,Z,how=h,**k); print(type(L).__name__,L.dist.name,nm,h,m.params.round(5),round(m.neg_ll(),3),m.maximum)
            except Exception as e: print(L.dist.name,nm,h,type(e).__name__,str(e)[:110])
m=sp.AFT(sp.LogLogistic).fit(x,Z,how="MPS"); z=[[.1,.2]]
for nm,f in (("rmst_cb",lambda **k:m.rmst_cb(4.,z,**k)),("cs_cb",lambda **k:m.cs_cb([3.],[1.],z,**k)),("cb hf",lambda **k:m.cb([3.],z,on="hf",**k)),("rmst_diff",lambda **k:m.rmst_diff(4.,z,[[1.,1.]],**k))):
    for k in ({},dict(method="bootstrap",n_boot=20,random_state=1)):
        try: print(nm,k.get("method"),str(f(**k))[:90])
        except Exception as e: print(nm,k.get("method"),type(e).__name__,str(e)[:170])
