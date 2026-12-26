# the code's own bound on the slope with exact ties, with few points and a short range, against the slope from the sum over subsets in 150 digits
import sys,time,mpmath as mp,numpy as np
from surpyval.univariate.regression.proportional_hazards import cox_likelihood as k
mp.mp.dps=150; rng=np.random.default_rng([19,int(sys.argv[1])]); t0=time.time(); n=bad=inf=0; tight=0; full=0
def L(a,W):
    return mp.fsum((-1)**bin(m).count("1")/(1+sum(a[i] for i in range(len(a)) if m>>i&1)/W) for m in range(2**len(a)))
while time.time()-t0<40:
    d=int(rng.integers(2,7)); w=int(rng.integers(1,8)); b=float(rng.choice([.3,2,8])); Zd=rng.normal(size=(d,1)); Zw=rng.normal(size=(w,1))
    k._EXACT_NODES,k._EXACT_DROP=(401,60.) if n%10==0 else (int(rng.integers(5,60)),float(rng.uniform(3,60)))
    std=k._EXACT_NODES==401
    with k.slope_errors() as e: g=k._exact_tie_term(Zd[:,0]*b,Zd,Zw[:,0]*b,Zw)[1]
    f=lambda b:mp.log(L([mp.exp(b*mp.mpf(float(z))) for z in Zd[:,0]],sum(mp.exp(b*mp.mpf(float(z))) for z in Zw[:,0])))
    off=abs(float(g[0]-mp.diff(f,mp.mpf(b)))); n+=1; B=float(e[0][0])
    if std: full=max(full,B); 
    if not np.isfinite(B): inf+=1; continue
    bad+=off>B+1e-13; tight=max(tight,off/B if off>1e-13 else 0)
print(sys.argv[1],"n",n,"no bound",inf,"off by more than the bound",bad,"nearest",tight,"largest bound with 401 points",full)
