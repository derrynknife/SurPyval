"""Bounds of additive hazards models: dump all for one tree. OUT SECONDS PART; seeds 20261228, 2521, PART, k"""
import sys,time,json,warnings,numpy as np,surpyval as sp
out,secs,part=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); I=np.inf
F={"Exponential":sp.ExponentialAH,"Weibull":sp.WeibullAH,"Rayleigh":sp.AH(sp.Rayleigh),"Gompertz":sp.AH(sp.Gompertz)}
end=time.time()+secs; k=0
with open(out,"w") as f:
    while time.time()<end:
        k+=1; r=np.random.default_rng([20261228,2521,part,k]); name=list(F)[k%4]; n=int(r.integers(8,60)); p=int(r.integers(1,4)); Z=np.column_stack([r.uniform(0,2,n) if j%2==0 else r.integers(0,2,n) for j in range(p)]).astype(float)
        x=10*r.weibull(1.5,n)*np.exp(-r.choice([0,.3,1])*Z[:,0]); e=np.quantile(x,r.choice([.5,.8,1])); c=(x>e)*1; x=np.minimum(x,e); u=float(r.choice([1,1,1e-3,1e4])); kw=dict(Z=Z,c=c)
        if r.random()<.35: kw["tl"]=np.where(r.random(n)<.5,x*r.random(n)*.9,0)*u
        if r.random()<.25: q=r.random(n)<.3; kw["c"]=np.where(q,-1,c); 
        if "tl" in kw: kw["c"]=c
        if r.random()<.3: kw["n"]=r.integers(1,5,n)
        a=float(r.choice([.5,.2,.05,.01,1e-4])); z=Z[int(r.integers(n))][None]
        if r.random()<.3: z=z*0+r.random(p)*3
        rec=dict(k=k,name=name,n=n,p=p,a=a,kw=sorted(kw))
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            try: M=F[name].fit(x*u,**kw)
            except Exception as E_: f.write(json.dumps({**rec,"fit":type(E_).__name__})+"\n"); continue
        rec["par"]=M.params.tolist(); rec["ll"]=float(M.neg_ll())
        tt=[float(np.quantile(x*u,.5)),float(x.max()*u)]
        J=dict(mean=lambda:M.mean_cb(z,alpha_ci=a,method="lr"),sf=lambda:M.cb(tt,z,on="sf",alpha_ci=a,method="lr"),df=lambda:M.cb(tt,z,on="df",alpha_ci=a,method="lr"),hf=lambda:M.cb(tt[:1],z,on="hf",alpha_ci=a,method="lr"),q=lambda:M.quantile_cb(.3,z,alpha_ci=a,method="lr"),co=lambda:M.param_cb("coef_0",alpha_ci=a,method="lr"),p0=lambda:M.param_cb(M.parameter_names[0],alpha_ci=a,method="lr"),up=lambda:M.mean_cb(z,alpha_ci=a,method="lr",bound="upper"))
        for nm,g in J.items():
            s=time.perf_counter()
            with warnings.catch_warnings(record=True) as Q:
                warnings.simplefilter("always")
                try: v=np.ravel(np.asarray(g(),float)).tolist()
                except Exception as E_: v=type(E_).__name__+str(E_)[:80]
            rec[nm]=[v,sorted({str(q.message)[:90] for q in Q}),round(time.perf_counter()-s,4)]
        f.write(json.dumps(rec)+"\n"); f.flush()
