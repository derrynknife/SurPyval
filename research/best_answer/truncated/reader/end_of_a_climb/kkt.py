"""Is the best flat LogNormal of _flat_probit the best?  First-order conditions
with units at the corner: the pull left over must be their mix with shares in
[0,1].  python kkt.py LAST"""
import sys,numpy as np
from scipy.optimize import lsq_linear
import surpyval.utils.windowed_maximum_proof as W
from surpyval.utils.windowed_maximum_proof import Seen
np.seterr(all="ignore"); INF=np.inf; bad=[];tot=0;none=0
for seed in range(int(sys.argv[1])):
    rng=np.random.default_rng([seed,76]); N=int(rng.integers(5,40)); p=int(rng.integers(1,4))
    Z=np.round(rng.normal(size=(N,p)),int(rng.integers(0,3))); s=np.round(rng.random(N),2)+.01; l=np.round(s*rng.random(N),3)*.95
    f=rng.random(N)<rng.choice([.3,.6]); f[0]=True; new=(~f)&(rng.random(N)<rng.choice([0,.2])); l=np.where(new,-INF,l)
    rg=f&(rng.random(N)<.3); e=np.where(rg,s+.1,np.where(f,s,INF)); n=np.round(10**rng.uniform(0,rng.choice([.1,3]),N))
    S=Seen(s,e,l,np.full(N,INF),np.c_[np.ones(N),Z],n,1e-10,0.); a=W._flat_probit(S)
    if a is None or a[1] is None: none+=1; continue
    tot+=1; eta=S.X@a[1]; w=S.watched; u=np.max(np.abs(eta)); E=S.width; x=np.where(rg,eta*E,1)
    d=np.where(f,np.where(rg,W._share(x),1)/np.where(f,eta,1),0)-np.where(eta>1e-7*u,w,0)
    at=(np.abs(eta)<=1e-7*u)&~f; gr=S.X.T@(n*d); scale=np.sqrt((S.X**2).T@(n*np.abs(d)+n*w)**2)
    if at.any():
        A=(S.X[at]*np.where(new[at],n[at],n[at]*w[at])[:,None]).T/scale[:,None]
        res=lsq_linear(A,gr/scale,(0,np.where(new[at],INF,1)),tol=1e-14).fun
    else: res=gr/scale
    q=float(np.max(np.abs(res)))
    if q>1e-6: bad.append((q,seed,int(at.sum())))
bad.sort(reverse=True); print("answered",tot,"none",none,"not the best by first order:",len(bad),bad[:8])
