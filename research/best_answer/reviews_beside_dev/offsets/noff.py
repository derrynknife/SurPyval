"""Fits of every kind, for two trees side by side. noff.py OUT PART OF N OFFSET(0/1)"""
import sys,json,time,warnings,numpy as np,surpyval as sp
OUT,P,Q,N,OF=sys.argv[1],*map(int,sys.argv[2:6]); INF=np.inf
L=["Weibull","Exponential","Rayleigh","LogNormal","LogLogistic","Gompertz","Gamma","InverseGaussian","Gumbel","GumbelLEV","Normal","Logistic","BirnbaumSaunders","ExpoWeibull","Uniform","GeneralizedGamma"]
LO=["Exponential","Rayleigh","Gompertz","Weibull","LogNormal","LogLogistic","Gamma","InverseGaussian"]
out=open(OUT,"w")
for i in range(P,N,Q):
    r=np.random.default_rng([2712,26,i,OF]); names=LO if OF else L; nm=names[int(r.integers(4 if False else len(names)))]
    if OF and r.uniform()<.4: nm=("Exponential","Rayleigh")[i%2]
    m=int(r.choice([2,3,4,6,10,25,60])); k=r.choice([.7,1.5,4]); x=np.exp(np.log(-np.log(r.uniform(size=m)))/k)*10+(r.choice([0,5,30]) if OF else 0)
    if r.uniform()<.4: x=np.round(x)+1
    unit=10.**r.choice([0,0,0,0,-9,9]); x=x*unit; kind=str(r.choice(["fail","right","left","both","interval","all"],p=[.3,.3,.1,.1,.1,.1])); u=r.uniform(size=m); c=np.zeros(m,int)
    if kind in("right","both","all"): c[u<.35]=1
    if kind in("left","both","all"): c[u>.8]=-1
    if kind in("interval","all"): c[(u>.4)&(u<.6)]=2
    if kind=="all" or r.uniform()<.0: pass
    if not (c==0).any(): c[0]=0
    X=[[float(a),float(a)*1.3] if q==2 else float(a) for a,q in zip(x,c)] if (c==2).any() else x
    n=r.integers(1,5,m) if r.uniform()<.25 else None; w=r.uniform(.2,2,m) if r.uniform()<.15 else None; kw={}
    if w is not None: kw["weights"]=w
    q=r.uniform(); win="none"
    if q<.1: win="tl1"; kw["tl"]=float(x.min()*.6)
    elif q<.2: win="tlrows"; kw["tl"]=x*r.uniform(0,.9,m)*(r.uniform(size=m)<.6)
    elif q<.28: win="tr1"; kw["tr"]=float(x.max()*1.5)
    elif q<.33: win="trrows"; kw["tr"]=x*1.35*(1+r.uniform(0,1,m))
    if "tl" in kw and nm in("Normal","Logistic","Gumbel","GumbelLEV") and win=="tlrows": kw["tl"]=np.where(kw["tl"]==0,-INF,kw["tl"])
    opt="offset" if OF else "plain"; z=r.uniform(); sup=nm not in("Normal","Logistic","Gumbel","GumbelLEV","Uniform")
    if OF: kw["offset"]=True
    if z<.1: kw["lfp"]=True; opt+=" lfp"
    elif z<.17 and sup: kw["zi"]=True; opt+=" zi"; X=[*X,0.] if (c==2).any() else np.r_[x,0.]; c=np.r_[c,0]; n=None if n is None else np.r_[n,2]; [kw.__setitem__(v,np.r_[kw[v],(1. if v=="weights" else 0. if v=="tl" else INF)]) for v in("tl","tr","weights") if v in kw and np.ndim(kw[v])]
    elif z<.24: kw["hr"]=float(r.choice([.3,2,5])); opt+=" hr"
    elif z<.31:
        p=getattr(sp,nm).parameter_names; p=p[int(r.integers(len(p)))]; kw["fixed"]={p:{"alpha":10*unit if nm!="Gamma" else 1.5,"beta":1.5,"mu":np.log(10*unit) if nm=="LogNormal" else 10*unit,"sigma":1. if nm in("LogNormal",) else 10*unit}.get(p,1.)}; opt+=" fixed"
    t=time.time(); R=dict(i=i,nm=nm,m=m,kind=kind,win=win,opt=opt,w=w is not None,n=n is not None)
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try:
            f=getattr(sp,nm).fit(X,c=c,n=n,**kw); R["t"]=time.time()-t; h=f.maximum_check() if (OF or f.maximum=="verified") else None
            R.update(p=[float(v).hex() for v in np.r_[f.params,getattr(f,"gamma",0) or 0,getattr(f,"lfp_p",1),getattr(f,"f0",0)]],ll=float(f.log_likelihood),mx=f.maximum,ex=f.maximum_exists,opt2=str(f.optimizer),gap=None if f.maximum_gap is None else float(f.maximum_gap),hs=h and h.status,th=h and h.theorem)
        except Exception as e: R.update(t=time.time()-t,err=type(e).__name__,msg=str(e)[:200])
        R["warn"]=sorted(str(v.message)[:120] for v in W)
    out.write(json.dumps(R)+"\n"); out.flush()
