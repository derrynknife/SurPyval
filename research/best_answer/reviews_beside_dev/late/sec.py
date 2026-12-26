"""Small frailty data of many kinds: the fit, and the best of a wide search in theta with the fit's own likelihood."""
import numpy as np,warnings,surpyval as sp,sys,json,time
from scipy.optimize import minimize
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
part=int(sys.argv[1]); out=open(sys.argv[2],"w"); wide=sys.argv[3]=="1"
for s in range(240):
    if s%2!=part: continue
    r=np.random.default_rng([9100,s]); G=int(r.integers(2,9)); k=r.integers(1,5,G); g=np.repeat(np.arange(G),k); m=g.size; th=r.choice([.0,.5,2.]); u=r.gamma(1/th,th,G)[g] if th else np.ones(m); kind=["exact","late groups","late units","inspected"][s%4]; tl=np.where(r.random(m)<.5,1.,0.)
    x=(tl if "late" in kind else 0)+3*(r.exponential(1,m)/np.maximum(u,1e-9))**.7+.05; x=np.minimum(x,1e3); x=np.round(x,2 if s%3 else 0)+.1; c=(r.random(m)<.2).astype(int); Z=r.integers(0,2,(m,1))*1. if s%5<2 else None; D=[sp.Weibull,sp.Exponential,sp.Gamma,sp.LogNormal][int(r.integers(4))]; l=["gamma","lognormal","inverse_gaussian","positive_stable"][int(r.integers(4))]
    if kind=="inspected" and l=="positive_stable": l="gamma"
    kw=dict(Z=Z,c=c,groups=g); X=x
    if "late" in kind: kw.update(tl=tl,entry_selects=kind[5:])
    if kind=="inspected": X=np.c_[np.floor(x),np.where(c==1,np.floor(x),np.floor(x)+1)]; X[X[:,0]==0,0]=.0; kw["c"]=np.where(c==1,1,2); X[(c==1)]=np.maximum(X[(c==1)],.5)
    F=FrailtyFitter.create(D,l); t=time.time()
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: M=F.fit(X,**kw)
        except Exception as e: out.write(json.dumps([s,kind,D.name,l,"REF "+str(e)[:60],None,None,None,None,None])+"\n"); continue
    t=time.time()-t; best=None
    if wide:
        warnings.simplefilter("ignore"); d=M._fit_data; nb=0 if Z is None else 1; p=np.asarray(M.params,float); kd=len(M.dist_params); pos=[b==(0,None) for b in map(tuple,D.bounds)]
        if np.isfinite(p).all():
            def nat(v): 
                q=np.array(v,float); q[:kd]=[np.exp(np.clip(a,-40,40)) if z else a for a,z in zip(v[:kd],pos)]; q[-1]=1/(1+np.exp(-v[-1])) if l=="positive_stable" else np.exp(np.clip(v[-1],-20,12)); return q
            nl=lambda v:(lambda y:y if np.isfinite(y) else 1e9)(float(F._neg_ll_of(nat(v),d,nb)))
            v0=np.array([np.log(a) if z else a for a,z in zip(p[:kd],pos)]+list(p[kd:-1]))
            R=[minimize(nl,np.r_[v0+j,q],method="Nelder-Mead",options=dict(maxiter=2500,maxfev=2500,xatol=1e-8,fatol=1e-10)) for j in (0,-1.) for q in ((-3,0,1,2.5) if l!="positive_stable" else (-2,0,1,2))]; b=min(R,key=lambda a:a.fun); best=[-b.fun,nat(b.x).tolist()]
    out.write(json.dumps([s,kind,D.name,l,M.maximum,-float(M._neg_ll),np.asarray(M.params,float).tolist(),best,t,[str(w.message)[:60]+("|LOOKED" if "found no higher peak" in str(w.message) else "") for w in W]])+"\n"); out.flush()
