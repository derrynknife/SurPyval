# maximum_check of a model whose parameters are put a little off its maximum by hand: never "proven". seeds first
import warnings,copy,collections,numpy as np,surpyval as sp,sys,time; warnings.simplefilter("ignore")
C=collections.Counter(); bad=[]; end=time.time()+float(sys.argv[1])
for s in range(10**6):
    if time.time()>end: break
    r=np.random.default_rng([136,s]); n=int(r.integers(4,12)); x=np.round(r.uniform(1,9,n),1); nm=("Normal","Logistic","Gumbel","GumbelLEV","Weibull","LogNormal","LogLogistic","Gompertz")[s%8]; E=(1e5,1e8,8e9)[(s//8)%3]
    c=(r.random(n)<.25).astype(int); c[:2]=0; tl=(-np.inf if nm in("Normal","Logistic","Gumbel","GumbelLEV") and s%3 else 0.); t=np.c_[np.full(n,tl),np.where(r.random(n)<r.choice([1,.6]),E,np.inf)]
    try: m=getattr(sp,nm).fit(x,c=c,t=t)
    except Exception as e: C[type(e).__name__]+=1; continue
    if m.maximum not in("verified","not proven"): C[nm,m.maximum]+=1; continue
    a=m.maximum_check().status; w=copy.deepcopy(m); w.params=np.asarray(m.params)*np.array([1+10**r.uniform(-4,-1),1+10**r.uniform(-4,-1)]); 
    for k in("_kept_check","_maximum_check","_saved_optima"): w.__dict__.pop(k,None)
    q=w.maximum_check(); f=lambda p:-float(m.dist._neg_ll_func(m.surv_data,*p,0.,0.,1.)); C["right",a]+=1; C["off",q.status]+=1
    if q.status=="proven" and (q.gap is None or f(m.params)-f(w.params)>q.gap+1e-9): bad.append((s,nm,"%g"%E,f(m.params)-f(w.params),q.gap,q.why[:60]))
print(s,C); print("false proofs",len(bad),bad[:5])
