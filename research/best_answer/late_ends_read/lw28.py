# Logistic (and two others) with a far start: what maximum_check says of the fit and of parameters put a little off. seeds first
import warnings,copy,collections,numpy as np,surpyval as sp,sys,time; warnings.simplefilter("ignore"); print(sp.__file__)
C=collections.Counter(); ex={}; part,end=int(sys.argv[2]),time.time()+float(sys.argv[1])
for s in range(part,10**6,2):
    if time.time()>end: break
    r=np.random.default_rng([142,s]); nm=("Logistic","Logistic","Logistic","Normal","GumbelLEV")[(s//2)%5]; n=int(r.integers(4,9)); x=np.round(r.uniform(1,9,n),1); E=(1e5,1e9,1e11,1e13,1e15,1e18)[(s//10)%6]; c=r.choice([0,0,0,1,-1],n); D=getattr(sp,nm)
    t=np.c_[np.where(r.random(n)<.7,-E,-np.inf),np.where(r.random(n)<.4,np.round(x+r.uniform(.3,6,n),1),np.inf)]
    try: m=D.fit(x,c=c,t=t)
    except Exception as e: C[nm,type(e).__name__]+=1; continue
    if m.maximum=="no finite maximum": continue
    f=lambda p:-float(D._neg_ll_func(m.surv_data,*p,0.,0.,1.)); w=copy.deepcopy(m); w.params=np.asarray(m.params)*(1+10**r.uniform(-3,-1,2))
    for k in("_kept_check","_maximum_check","_saved_optima"): w.__dict__.pop(k,None)
    for lab,q,o in(("fit",m.maximum_check(),m),("off",w.maximum_check(),w)):
        true=f(m.params)-f(o.params); wrong=""
        if q.status=="beaten" and not f(q.params)>f(o.params): wrong="FALSE beaten"
        if q.status=="beaten" and not wrong and abs(q.by-(f(q.params)-f(o.params)))>1e-3*max(1,q.by): wrong="beaten, by a wrong number"
        if q.status=="proven" and true>(q.gap or 0)+1e-7: wrong="FALSE proven"
        C[nm,"%g"%E,lab,q.status,wrong]+=1
        if wrong: ex.setdefault((nm,wrong),[]).append((s,"%g"%E,x.tolist(),c.tolist(),t.tolist(),o.params.tolist(),f(o.params),q.status,getattr(q,"by",None),q.gap,"truly below by",true))
for k,v in sorted(C.items(),key=str): print(k,v)
for k,v in ex.items(): print(k,len(v)); [print("   ",q) for q in v[:3]]
