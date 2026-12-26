"""kkt.py with weights up to 1e6, few groups and small near-doubles of a failure's
covariates: first-order conditions at the point of _flat_probit, and the value a
bounded search from there still gains.  python kkt2.py FIRST LAST"""
import sys,numpy as np
from scipy.optimize import lsq_linear
import surpyval.utils.windowed_maximum_proof as W
from surpyval.utils.windowed_maximum_proof import Seen
np.seterr(all="ignore"); INF=np.inf; bad=[];tot=0;none=0
for seed in range(int(sys.argv[1]),int(sys.argv[2])):
    rng=np.random.default_rng([seed,80]); G=int(rng.integers(2,5)); m=int(rng.integers(2,4)); base=np.round(rng.normal(size=(G,G)),1); base[:,0]=1
    g=np.repeat(np.arange(G),m); N=g.size; X=base[g].copy(); f=rng.random(N)<.5; f[::m]=True
    move=(~f)&(rng.random(N)<.7); X[move,1:]+=(10.**-rng.uniform(1,7,N)[:,None]*np.round(rng.normal(size=(N,G-1)),1))[move]
    s=np.round(rng.random(N),3)+.005; s/=s.max(); l=np.round(s*rng.random(N),3)*.95; n=np.round(10**rng.uniform(0,6,N))
    if np.any(s<=l): continue
    S=Seen(s,np.where(f,s,INF),l,np.full(N,INF),X,n,1e-10,0.); a=W._flat_probit(S)
    if a is None or a[1] is None: none+=1; continue
    tot+=1; k=getattr(a[1],"k",a[1]); eta=X@k; w=S.watched; u=np.max(np.abs(eta))
    # price of every unit of rate; a unit within 1e-7 of 0 may take a share in [0,1]
    at=(np.abs(eta)<=1e-7*u)&~f; d=np.where(f,1/np.where(f,eta,1)-w,np.where(eta>0,-w,0)); d[at]=0
    # in the measure of the failures' bend: what a step would still gain
    B=(X[f].T*(n[f]/eta[f]**2))@X[f]; 
    try: L=np.linalg.inv(np.linalg.cholesky(B))
    except np.linalg.LinAlgError: none+=1; continue
    gr=L@(X.T@(n*d)); A=(L@(X[at]*(n*w)[at,None]).T) if at.any() else None
    res=lsq_linear(A,gr,(0,1),tol=1e-14).fun if at.any() else gr
    gain=float(res@res)/2
    if gain>1e-6*(1+0*abs(a[0])): bad.append((gain,seed,int(at.sum()),float(eta[f].min()/u),a[0]))
bad.sort(reverse=True); print("answered",tot,"none",none,"a step still promises over 1e-6:",len(bad)); [print("  gain %.3g seed %d at the corner %d least failed rate %.2g value %.8g"%b) for b in bad[:8]]
