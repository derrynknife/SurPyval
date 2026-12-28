"""quantile_cb, cb and param_cb of the distributional and cure regressions on small samples: dq.py OUT PART OF N (same form as run.py)"""
import sys,json,time,warnings,numpy as np,surpyval as sp
out,P,Q,N=open(sys.argv[1],'w'),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
D={"WD":lambda:sp.WeibullDistributional,"LD":lambda:sp.LogNormalDistributional,"GD":lambda:sp.Distributional(sp.Gamma),"ND":lambda:sp.Distributional(sp.Normal),"EWD":lambda:sp.Distributional(sp.ExpoWeibull),"WC":lambda:sp.WeibullMixtureCure,"LC":lambda:sp.LogNormalMixtureCure,"PW":lambda:sp.PromotionTimeCure(sp.Weibull),"PG":lambda:sp.PromotionTimeCure(sp.Gamma)}
for j in range(P,N,Q):
    r=np.random.default_rng([281228,98,j]); nm=list(D)[j%9]; m=int(r.choice([6,10,20,50])); Z=r.normal(size=(m,1)) if r.uniform()<.6 else np.c_[r.normal(size=m),r.integers(0,2,m)]; x=10*r.weibull(1.5,m)*np.exp(-.4*Z[:,0])+.01; c=(r.uniform(size=m)<.25).astype(int); c[0]=0
    if nm[1:]=="C" or nm[0]=="P": nv=r.uniform(size=m)<.35; x=np.where(nv,60.,x); c=np.where(nv,1,c)
    kw={}
    if j%4==1: kw["tl"]=np.where(r.uniform(size=m)<.5,.4*x,0.)
    if j%4==2: kw["n"]=r.integers(1,5,m)
    R=dict(j=j,nm=nm,m=m,kind=str(list(kw))); z=np.array([[.2]*Z.shape[1]]); al=float(r.choice([.05,.2,.01]))
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: M=D[nm]().fit(x,Z,c=c,**kw)
        except Exception as e: R["fit"]=type(e).__name__+str(e)[:80]; print(json.dumps(R),file=out,flush=True); continue
        R["p"]=np.asarray(M.params,float).tolist(); v={}
        for k,f in dict(q2=lambda:M.quantile_cb(.2,z,alpha_ci=al,method="lr"),q01=lambda:M.quantile_cb([.01,.4],z,alpha_ci=al,bound="lower",method="lr"),sf=lambda:M.cb([5.],z,on="sf",alpha_ci=al,method="lr"),p0=lambda:M.param_cb(M.parameter_names[0],alpha_ci=al,method="lr")).items():
            t=time.process_time()
            try: a=np.asarray(f(),float).ravel().tolist()
            except Exception as e: a=type(e).__name__+str(e)[:100]
            v[k]=a; R.setdefault("t",{})[k]=round(time.process_time()-t,2)
        R["v"]=v
    R["w"]=sorted({str(q.message)[:260] for q in W}); print(json.dumps(R),file=out,flush=True)
