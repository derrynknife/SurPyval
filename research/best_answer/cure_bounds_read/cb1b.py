# LR bounds of promotion-time cures, no plateau and plateau; ends beside a brute-force profile. seeds first
import sys,pickle,time,warnings,numpy as np,surpyval as sp
from scipy.optimize import minimize; from scipy.stats import chi2
from surpyval.univariate.regression._likelihood_ratio import lr_search
print(sp.__file__,flush=True)
part,P,secs=int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); O={}; end=time.time()+secs
def quiet(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: v=f()
        except Exception as e: v=type(e).__name__+": "+str(e)[:150]
    return v,[str(i.message)[:160] for i in w]
def prof(m,idx,val,held):
    "least deviance with parameter idx at val, from theta 0.5..1e12, time scale following"
    p0=np.array(m.params,float); names=list(m.parameter_names); k=names.index("theta"); S=lr_search(m,reported=True); nll=S.neg_ll; L=len(p0); pos=[i<=k and names[i]!="mu" for i in range(L)]
    free=[j for j in range(L) if j!=idx and j not in held]; n0=float(nll(p0)); x=np.asarray(m.data.x,float); lat=m.distribution.latency; t=float(np.median(x)); H=1.
    def dev(u,full=False):
        p=p0.copy(); p[idx]=val
        for j,v in zip(free,u): p[j]=np.exp(v) if pos[j] else v
        if full: return p
        with np.errstate(all="ignore"):
            try: v=2*(float(nll(p))-n0)
            except Exception: return 1e6
        return v if np.isfinite(v) else 1e6
    best=1e6
    for th in (1.,3.,8.,20.,60.,300.,1e4,1e7,1e10):
        for h in (.7,2.):
            p=p0.copy(); p[idx]=val
            if k in free: p[k]=th
            with np.errstate(all="ignore"):
                try:
                    a=np.array(p[:k]); q=float(np.ravel(lat.qf(min(h/p[k],.999),*a))[0]); r=t/q
                    if names[0]=="mu" and 0 in free: p[0]+=np.log(r)
                    elif names[0] in("alpha",) and 0 in free: p[0]*=r
                    elif names[0] in("failure_rate","lambda") and 0 in free: p[0]/=r
                except Exception: pass
                u=np.array([np.log(p[j]) if pos[j] else p[j] for j in free])
            if not np.all(np.isfinite(u)) : continue
            s=minimize(dev,u,method="Nelder-Mead",options=dict(maxiter=500,xatol=1e-6,fatol=1e-8)); 
            if s.fun<best: best=s.fun; bu=s.x
    if best<1e6:
        for _ in range(2):
            s=minimize(dev,bu,method="Nelder-Mead",options=dict(maxiter=900,xatol=1e-8,fatol=1e-10)); 
            if s.fun<=best: best,bu=s.fun,s.x
    return best
s=part
while time.time()<end:
    r=np.random.default_rng([127,s]); lat=("Weibull","LogLogistic","LogNormal","Exponential")[s//P%4]; n=int(r.choice([10,14,25])); q=int(r.choice([1,1,2])); big=[1.,1.,1.,50.,1e4][int(r.integers(5))]
    Z=(r.integers(0,2,(n,q)) if r.random()<.6 else r.normal(size=(n,q)))*big; b=r.normal(0,.5,q)/big; th=float(r.choice([1.5,4.,1e6,1e6,1e6])); U=float(10**r.choice([0,0,-6,6.]))
    e=r.exponential(size=n)/np.exp(Z@b); u=np.where(e<th,e/th,1.); x=np.where(u<1,(-np.log1p(-u))**(1/1.8)*(th**(1/1.8)),np.inf)*10; cut=r.choice([np.inf,18.,12.]); cut=min(cut,60. if th<10 else np.inf); c=(x>cut).astype(int); x=np.where(c==1,np.minimum(cut,1e3),x)*U
    kw=dict(Z=Z,c=c)
    if r.random()<.25: kw["center"]=True
    mode=["free","free","free","theta","coef"][int(r.integers(5))]
    if mode=="theta": kw["fixed"]={"theta":float(r.choice([5.,1e5]))}
    if mode=="coef": kw["fixed"]={"theta_coef_0":0.}
    m,w=quiet(lambda:sp.PromotionTimeCure(getattr(sp,lat)).fit(x,**kw))
    if isinstance(m,str): O[s]=("fit",m); s+=P; continue
    names=list(m.parameter_names); held={names.index(h) for h in kw.get("fixed",{})}; al=[.05,.2,.01][int(r.integers(3))]; bd=["two-sided","lower","upper"][int(r.choice([0,0,1,2]))]
    info=dict(lat=lat,n=n,mode=mode,big=big,U=U,al=al,bd=bd,params=np.array(m.params),names=names,label=m.maximum,center=kw.get("center"))
    free=[j for j in range(len(names)) if j not in held]
    pick=[int(i) for i in r.choice(free,min(2,len(free)),replace=False)]; res={}
    for i in pick:
        t0=time.time(); v,w=quiet(lambda:m.param_cb(names[i],alpha_ci=al,bound=bd,method="lr")); dt=time.time()-t0; crit=chi2.ppf(1-al if bd=="two-sided" else 1-2*al,1); D=[]
        if not isinstance(v,str):
            for e1 in np.ravel(v): D.append(prof(m,i,e1,held)-crit if np.isfinite(e1) and e1!=0 else None)
        res[names[i]]=(v if isinstance(v,str) else np.ravel(v).tolist(),D,w,dt)
    z=Z[:2]; tt=float(np.median(x)); res["sf"]=quiet(lambda:np.ravel(m.cb([tt],z[:1],on="sf",method="lr",alpha_ci=al)).tolist())
    res["mean"]=[quiet(lambda:np.ravel(m.mean_cb(np.where(np.arange(2)[:,None]==1,np.nan,z) if r2 else z,method=me,**k2)).tolist()) for me,k2,r2 in(("lr",{},0),("wald",{},0),("bootstrap",dict(n_boot=5,random_state=1),0),("lr",{},1),("wald",{},1))]
    O[s]=(info,res); pickle.dump(O,open(sys.argv[1],"wb")); s+=P
print(len(O))
