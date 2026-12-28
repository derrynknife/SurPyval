"""Gamma fits of every kind, for trees side by side. gam.py OUT N PART OF"""
import sys,json,time,warnings,numpy as np,surpyval as sp
INF=np.inf
def case(i):
    r=np.random.default_rng([281228,1,i]); m=int(r.choice([1,2,3,4,6,12,40,150],p=[.03,.1,.1,.12,.15,.2,.2,.1])); k=10**r.uniform(-2.5,5) if i%3 else 10**r.uniform(-.5,1); x=r.gamma(k,1/k,m); x=np.maximum(x,1e-280)
    if r.uniform()<.3: x=np.round(x,2)+.01
    unit=10.**r.choice([0,0,0,0,-6,6,-100,100]); u=r.uniform(size=m); kind=str(r.choice(["fail","right","early","heavy","left","all"],p=[.25,.35,.1,.12,.08,.1])); c=np.zeros(m,int)
    if kind in("right","all"): c[u<r.choice([.2,.6,.9])]=1
    if kind=="early": c[u<.5]=1; x=np.where(c==1,x*10.**r.uniform(-8,0),x)
    if kind=="heavy": end=np.quantile(x,.3); c=(x>end)*1; x=np.minimum(x,end)
    if kind in("left","all"): c[u>.8]=-1
    if kind=="all": c[(u>.6)&(u<.75)]=2
    if not (c==0).any() and r.uniform()<.9: c[0]=0
    x=x*unit; X=[[float(a),float(a)*1.3] if q==2 else float(a) for a,q in zip(x,c)] if (c==2).any() else x; kw={}; n=None
    if r.uniform()<.35: n=r.integers(1,5,m)*np.where((c==1)&(r.uniform()<.2),10**int(r.integers(1,6)),1)
    w=r.uniform()
    if w<.12: kw["w"]=r.uniform(.2,2,m)
    elif w<.18: kw["w"]=np.full(m,2.5)
    q=r.uniform(); win="none"
    if q<.07: win="tl"; kw["tl"]=x*r.uniform(0,.9,m)
    elif q<.12: win="tr"; kw["tr"]=x*1.35*(1+r.uniform(0,1,m))
    z=r.uniform(); opt=""
    if z<.05: kw["offset"]=True; opt="offset"
    elif z<.09: kw["lfp"]=True; opt="lfp"
    elif z<.13 and not kw: kw["zi"]=True; opt="zi"; X=[*X,0.] if (c==2).any() else np.r_[x,0.]; c=np.r_[c,0]; n=None if n is None else np.r_[n,2]
    elif z<.16: kw["hr"]=2.; opt="hr"
    elif z<.2: kw["fixed"]={"alpha":float(k)} if i%2 else {"beta":float(k/unit)}; opt="fixed"
    elif z<.23: kw["init"]=[1.,1/unit]; opt="init"
    return X,c,n,kw,dict(i=i,m=m,k=k,unit=unit,kind=kind,win=win,opt=opt,w="none" if "w" not in kw else "alike" if np.ptp(kw["w"])==0 else "differ")
if __name__=="__main__":
    out=open(sys.argv[1],"w")
    for i in range(int(sys.argv[3]),int(sys.argv[2]),int(sys.argv[4])):
        X,c,n,kw,R=case(i); t=time.time()
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try:
                f=sp.Gamma.fit(X,c=c,n=n,**kw); R["t"]=time.time()-t; R.update(p=[float(v) for v in np.r_[f.params,getattr(f,"gamma",0) or 0,getattr(f,"lfp_p",1),getattr(f,"f0",0)]],ll=float(f.log_likelihood),mx=f.maximum,ex=f.maximum_exists if hasattr(f,"maximum_exists") else None,op=str(f.optimizer),gap=float(f.maximum_gap) if getattr(f,"maximum_gap",None) is not None else None)
                try: R["se"]=[float(v) for v in np.sqrt(np.diag(np.asarray(f.covariance() if callable(getattr(f,"covariance",None)) else f._covariance,float)))]
                except Exception as e: R["se"]=type(e).__name__
            except Exception as e: R.update(t=time.time()-t,err=type(e).__name__,msg=str(e)[:160])
        R["warn"]=sorted({str(v.message)[:110] for v in W if issubclass(v.category,UserWarning)}); out.write(json.dumps(R)+"\n"); out.flush()
