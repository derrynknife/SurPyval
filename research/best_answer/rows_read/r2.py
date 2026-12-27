import numpy as np, surpyval as sp, warnings
nan=np.nan; inf=np.inf
with warnings.catch_warnings(record=True) as W:
    warnings.simplefilter("always")
    d=sp.SurpyvalData([3,nan,7],xl=[2,5,nan],xr=[4,6,nan]); print("a row giving both:",d.x.tolist(),d.n,[str(w.message)[:80] for w in W])
for k in(dict(n=[0]),dict(n=[1.5]),dict(w=[0.]),dict(w=[-1.])):
    try: print(k,sp.SurpyvalData([3.],**k).n)
    except Exception as e: print(k,"refused",str(e)[:70])
# theorem 4 where the window lies below the law's ages
for r in(dict(x=[-2.],c=[1],tl=[-3.],tr=[-1.]),dict(x=[[-3.,-1.]],c=[2],tl=[-3.],tr=[-1.])):
    d=sp.SurpyvalData(**r); print(r,"Weibull log-lik",-sp.Weibull._neg_ll_func(d,4.,1.7,0,0,1.))
# theorem 3 (c)
d=sp.SurpyvalData([5,5,7],c=[0,0,1],tl=[1,2,0]); b=sp.SurpyvalData.from_xrd(*d.to_xrd()); print("x,c,n before",d.x,d.c,d.n,"after",b.x,b.c,b.n)
# stays, another clock, saving
d=sp.SurpyvalData([5e-324,1.7976931348623157e308,[2.,inf],[-inf,.1+.2]] ,c=[0,1,2,2],tl=[-inf,1e-300,-inf,-7.]); e=sp.SurpyvalData.from_dict(d.to_dict()); import json; f=sp.SurpyvalData.from_dict(json.loads(json.dumps(d.to_dict()))); print("saved",all(np.array_equal(getattr(d,q),getattr(h,q)) for q in("x","c","n","t") for h in(e,f)))
