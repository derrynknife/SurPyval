import warnings,numpy as np,surpyval as sp,time; warnings.simplefilter("ignore"); print(sp.__file__); k=0
for s in range(60):
    r=np.random.default_rng([137,s]); n=int(r.integers(4,12)); x=np.round(r.uniform(1,9,n),1); nm=("Logistic","Normal","Logistic","Gumbel","GumbelLEV")[s%5]; E=(1e6,1e13,1e18)[(s//8)%3]
    c=(r.random(n)<.25).astype(int); c[:2]=0; tl=(-np.inf if nm in("Normal","Logistic","Gumbel","GumbelLEV") and s%3 else 0.); r.random
    t=np.c_[np.where(r.random(n)<.7,-E,-np.inf),np.where(r.random(n)<.4,np.round(x+r.uniform(.3,6,n),1),np.inf)]
    D=getattr(sp,nm)
    if nm not in("Logistic","GumbelLEV") : continue
    try: m=D.fit(x,c=c,t=t)
    except Exception: continue
    t0=time.time(); q=m.maximum_check()
    if q.status=="beaten":
        k+=1; f=lambda p:-float(D._neg_ll_func(m.surv_data,*p,0.,0.,1.)); z=D.fit(x,c=c,t=np.c_[np.full(n,-np.inf),t[:,1]]); print(s,nm,"%g"%E,"fit",m.params,f(m.params),m.maximum,"| check:",{a:getattr(q,a) for a in q.__dataclass_fields__} if hasattr(q,"__dataclass_fields__") else str(q)[:500],"| without the start",z.params,f(z.params),z.maximum,z.maximum_check().status,flush=True)
        try: b=getattr(q,"params",None); print("    likelihood of the better one:",f(b) if b is not None else None)
        except Exception as e: print(e)
        if k==5: break
