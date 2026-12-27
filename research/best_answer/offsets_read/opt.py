"""Hazard ratios, held offsets, zeros, limited shares, mixtures; a user's own law. python opt.py SEED SETS OUT"""
import pickle,sys,time,warnings,numpy as np,surpyval as sp
from scipy.optimize import minimize
seed,sets,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; rng=np.random.default_rng([seed,16]); np.seterr(all="ignore"); res={}
F=["Weibull","Gumbel","Gompertz","Exponential","Rayleigh","Normal","LogNormal","Logistic","LogLogistic","GumbelLEV","BirnbaumSaunders","InverseGaussian","Gamma","DiscreteWeibull","Geometric"]
class MyGamma(type(sp.Gamma)): pass
def beat(f,m,data,offset,hr):
    """how much higher any other parameters are, f0 and p too"""
    own=np.random.default_rng(4); k=f.k; b=list(f.bounds); p0=np.array(m.params,float); g=float(m.gamma or 0); held=[m.f0,m.p] if hasattr(m,"p") else [m.f0,m.lfp_p]
    fz,fl=bool(held[0]>0),bool(getattr(m,"lfp",False))
    def un(u):
        p=[np.exp(v) if lo is not None and hi is None else 1/(1+np.exp(-v)) if lo is not None else v for v,(lo,hi) in zip(u,b)]
        i=k; q=1/(1+np.exp(-u[i])) if fl else 1.; i+=fl; z=q/(1+np.exp(-u[i])) if fz else 0.
        return p,z,q
    def nl(u):
        p,z,q=un(u)
        try: v=float(f._neg_ll_func(data,*p,g,z,q,hr=hr))
        except Exception: return 1e10
        return v if np.isfinite(v) else 1e10
    lo=[np.log(v) if l is not None and h is None else np.log(v/(1-v)) if l is not None else v for v,(l,h) in zip(p0,b)]
    best=1e10
    for j in range(8):
        u=np.r_[np.array(lo)+own.normal(0,[.1,.7,2][j%3],k)*np.where([l is None for l,_ in b],np.abs(lo)+1,1),own.normal(1,2,int(fl)+int(fz))]
        r=minimize(nl,u,method="Nelder-Mead",options=dict(maxiter=3000,xatol=1e-9,fatol=1e-10,adaptive=True)); r=minimize(nl,r.x,method="Nelder-Mead",options=dict(maxiter=3000,xatol=1e-9,fatol=1e-11)); best=min(best,r.fun)
    return -best+float(m.neg_ll())
for i in range(sets):
    n=int(rng.integers(5,30)); x=np.round(np.exp(rng.normal(2.5,.6,n)),1)+.2; c=rng.choice([0,1,-1,2],n,p=[[1,0,0,0],[.7,.3,0,0],[.6,.2,.1,.1]][i%3]); X=np.column_stack([x,x]); X[c==2,1]+=2; tl=np.where(rng.random(n)<.5,np.round(x*.5,1),-np.inf) if i%4==0 else None
    a=dict(x=X if (c==2).any() else x,c=c); 
    if tl is not None: a["tl"]=tl
    jobs=[]
    for q in range(3):
        k=F[(i*3+q)%15]; f=getattr(sp,k); disc=k in("DiscreteWeibull","Geometric"); d=dict(a)
        if disc: d=dict(x=np.maximum(np.round(x),1),c=np.where(c==2,0,c))
        jobs.append((k+" hr",f,d,dict(hr=float([.3,2.5,.8,6.][i%4]))))
        if not disc and k not in("Gumbel","Normal","Logistic","GumbelLEV"):
            jobs.append((k+" held offset",f,d,dict(offset=True,fixed={"gamma":float(round(x.min()*.4,2))} if tl is None else {"gamma":.05})))
            jobs.append((k+" held offset lfp",f,{y:v for y,v in d.items() if y!="tl"},dict(offset=True,lfp=True,fixed={"gamma":float(round(x.min()*.4,2))})))
            z=int(rng.integers(1,4)); X0=np.concatenate([np.zeros(z),x]); jobs.append((k+" zi",f,dict(x=X0,c=np.concatenate([np.zeros(z,int),np.where(c==2,0,c)])),dict(zi=True)))
            jobs.append((k+" zi offset",f,dict(x=X0,c=np.concatenate([np.zeros(z,int),np.where(c==1,1,0)])),dict(zi=True,offset=True)))
    jobs.append(("own Gamma offset",MyGamma("MyGamma") if i<2 else MyGamma("MyGamma"),dict(x=x[:4] if i%2 else x),dict(offset=True)))
    for j,(k,mm) in enumerate((("Exponential",2),("Rayleigh",2),("Geometric",2),("Poisson",2),("Weibull",2))):
        if (i+j)%5<2: jobs.append((k+" mix",None,dict(x=np.maximum(np.round(x),1) if k in("Geometric","Poisson") else x,c=np.where(c==1,1,0)),dict(dist=getattr(sp,k),m=mm)))
    for nm,f,d,kw in jobs:
        t=time.time()
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try:
                m=(sp.MixtureModel.fit if f is None else f.fit)(**d,**kw); r=dict(p=np.r_[np.ravel(m.params),float(getattr(m,"gamma",0) or 0)],v=-float(m.neg_ll()),m=m.maximum,ex=m.maximum_exists,e="",o=[])
            except Exception as e: m=None; r=dict(p=None,v=None,m=type(e).__name__,ex=None,e=str(e)[:200])
        r["w"]=[str(q.message) for q in W if "encountered" not in str(q.message)]; r["t"]=time.time()-t; r["d"]=(d,{a:b for a,b in kw.items() if a!="dist"})
        if m is not None and f is not None and m.maximum=="verified" and len(sys.argv)>4:
            try: r["beat"]=beat(f,m,m.surv_data,kw.get("offset"),kw.get("hr",1.))
            except Exception as e: r["beat"]=repr(e)[:80]
        res[i,nm]=r
    if i%5==0: pickle.dump(res,open(out,"wb"))
pickle.dump(res,open(out,"wb"))
