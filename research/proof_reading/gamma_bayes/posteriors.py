"""Bayesian process fits on ordinary and on awkward readings, with every
warning, one line each: run on several trees and compare. Seeds 0..71 fixed
before any run."""
import json,sys,warnings,time
import numpy as np, surpyval as sp
from surpyval.degradation import GammaProcess, WienerProcess
part=int(sys.argv[1])
def case(s):
    r=np.random.default_rng(500+s); u=int(r.integers(1,6)); m=int(r.integers(3,9))
    dt=r.choice([1.,2.,5.],m) if s%2 else np.full(m,float(r.integers(1,10)))
    rate=r.uniform(.2,2); b=r.uniform(.5,6); Z=None
    dy=r.gamma(rate*b*dt,1/b,(u,m))
    if s%6==4: Z=np.repeat(np.linspace(0,1,u),m+1); dy=r.gamma(rate*b*dt*np.exp(.8*np.linspace(0,1,u))[:,None],1/b)
    kind=("plain","round","coarse")[s%3]; 
    y=np.column_stack([np.zeros(u),np.cumsum(dy,1)])
    if kind=="round": y=np.round(y,1)
    if kind=="coarse": y=2*np.floor(y/2)
    x=np.tile(np.r_[0,np.cumsum(dt)],u)
    return x,y.ravel(),np.repeat(np.arange(u),m+1),Z,kind,rate,b
for s in range(72):
    if s%4!=part: continue
    x,y,i,Z,kind,rate,b=case(s)
    if Z is not None and np.ptp(Z)==0: Z=None
    for fam in ("gamma","wiener"):
        F=GammaProcess if fam=="gamma" else WienerProcess
        full={"alpha":sp.LogNormal.from_params([np.log(rate*b),.7]),"beta":sp.LogNormal.from_params([np.log(b),.7])} if fam=="gamma" else {"mu":sp.Normal.from_params([rate,.5]),"sigma":sp.LogNormal.from_params([-.5,.7])}
        if Z is not None: full["gamma_0"]=sp.Normal.from_params([.5,.7])
        one=dict(list(full.items())[1:2])
        for pn,pr in (("proper",full),("one",one),("flat",None)):
          for g in ((None,2.0) if fam=="gamma" and kind=="coarse" and Z is None and s%2 else (None,)):
            t=time.time(); kw={"gauge":g,"rounding":"floor"} if g else {}
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try:
                    M=F.fit_bayes(x,y,i,100.,Z=Z,y0=0.,priors=pr,**kw)
                    v=[float(a) for p in M.parameter_names for a in np.ravel(M.param_cri(p))]+[float(M.mean(**({"Z":[.5]} if Z is not None else {})))]
                    e=str(M.mle.maximum)
                except Exception as E: v=None; e=type(E).__name__+": "+str(E)
            print(json.dumps([f"{s} {kind} {fam} {pn} {g}{' Z' if Z is not None else ''}",v,e,sorted({a.category.__name__+": "+str(a.message) for a in w}),round(time.time()-t,2)]),flush=True)
