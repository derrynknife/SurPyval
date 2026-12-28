"""Bounds of promotion-time cure fits, dumped for one tree. OUT SECONDS PART; seeds 20261228,2526,PART,k"""
import sys,time,json,warnings,numpy as np,surpyval as sp
out,secs,part=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); end=time.time()+secs; k=0
L=("Weibull","LogNormal","LogLogistic","Exponential","Gamma","Rayleigh","Gompertz")
def q(f):
    with warnings.catch_warnings(record=True) as Q:
        warnings.simplefilter("always"); s=time.perf_counter()
        try: v=np.ravel(np.asarray(f(),float)).tolist()
        except Exception as e: v=type(e).__name__+": "+str(e)[:80]
        return [v,sorted({str(w.message)[:80] for w in Q}),round(time.perf_counter()-s,2)]
with open(out,"w") as f:
    while time.time()<end:
        k+=1; r=np.random.default_rng([20261228,2526,part,k]); d=L[int(r.integers(len(L)))]; n=int(r.integers(10,40)); p=int(r.integers(1,3)); Z=np.column_stack([r.integers(0,2,n) if j else r.normal(size=n) for j in range(p)]).astype(float)
        x=10*r.weibull(r.choice([1.2,2,3]),n)*np.exp(.3*Z[:,0]); h=np.quantile(x,r.choice([.85,1.])); c=(x>h)*1; x=np.minimum(x,h)
        if r.random()<.3: c=np.where((c==0)&(r.random(n)<.25),-1,c)
        uz,off,ut=float(r.choice([1,1,1e4,1e-4])),float(r.choice([0,0,30])),float(r.choice([1,1,1e5,1e-5])); kw=dict(Z=(Z+off)*uz,c=c)
        if r.random()<.3 and not (c==-1).any(): kw["tl"]=np.where(r.random(n)<.5,x*.5*r.random(n),0)*ut
        if r.random()<.3: kw["n"]=r.integers(1,4,n)
        pn=getattr(sp,d).parameter_names; cv=[None,{"theta":list(range(p))},{pn[0]:list(range(p))}][int(r.integers(3))]
        a=float(r.choice([.3,.05,.01])); rec=dict(k=k,d=d,n=n,cv=str(cv),uz=uz,off=off,ut=ut,a=a,kw=sorted(kw))
        try:
            with warnings.catch_warnings(): warnings.simplefilter("ignore"); M=sp.PromotionTimeCure(getattr(sp,d),covariates=cv).fit(x*ut,**kw)
        except Exception as e: rec["fit"]=type(e).__name__; f.write(json.dumps(rec)+"\n"); continue
        rec["par"]=dict(zip(M.parameter_names,M.params.tolist())); rec["ll"]=float(M.neg_ll()); z=kw["Z"][:1]; A={}
        for nm in M.parameter_names: A[nm]=q(lambda:M.param_cb(nm,alpha_ci=a,method="lr"))
        A["mean"]=q(lambda:M.mean_cb(z,alpha_ci=a,method="lr")); A["wmean"]=q(lambda:M.mean_cb(z,alpha_ci=a)); A["sf"]=q(lambda:M.cb([float(np.median(x)*ut)],z,on="sf",alpha_ci=a,method="lr")); A["mtrue"]=q(lambda:M.mean(z))
        rec["A"]=A; f.write(json.dumps(rec)+"\n"); f.flush()
