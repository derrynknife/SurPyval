# NegativeBinomial windows: log(1 + rho_k + rho_k rho_(k+1) + ...) against 60 digits, beside what at() allows for it, 32 eps (1 + |log|)
import numpy as np,mpmath as mp,sys,time
from surpyval.univariate.parametric import _negative_binomial_windows as W
mp.mp.dps=60; np.seterr(all='ignore'); T0=time.time(); b=int(sys.argv[1]); rng=np.random.default_rng([4711,b]); out=[]; nan=0; n=0
S=W._Rows.__new__(W._Rows)
def true(k,u,v):
    a,q=mp.exp(mp.mpf(u)),mp.exp(mp.mpf(v)); t=s=mp.mpf(1); y=k; m=0
    if q>1-mp.mpf(10)**-3 or a>30000: return None
    while m<400000:
        r=(a+q*y)/(y+1); t*=r; s+=t; y+=1; m+=1
        rr=max((a+q*y)/(y+1),q)
        if rr<1 and t*rr/(1-rr)<s*mp.mpf(10)**-25: return mp.log(s)
    return None
while time.time()-T0<48:
    u=rng.uniform(*[(-12,3),(3,9.5),(-200,-12)][rng.choice(3,p=[.4,.5,.1])]); v=-10.**rng.uniform(-2.9,1.6); k=int(rng.choice([0,1,2,5,20,100,500,2000])); 
    if k>=1 and rng.random()<.5: # near the mean, where the ways meet
        k=max(1,int(np.exp(u)/-np.expm1(v)*np.exp(rng.normal(0,.3)))); 
        if k>3000: continue
    t=true(k,u,v)
    if t is None: continue
    g=S._tail(k,np.array([np.exp(u)]),np.array([v]))[0] if k else S._tail(0,np.array([np.exp(u)]),np.array([v]))[0]; n+=1
    if np.isnan(g): nan+=1; continue
    e=float(abs(mp.mpf(g)-t)); 
    # moving a by its own rounding: slope of the log in u times eps |u| is allowed too, as a floor for the reference
    out.append((e/(32*W._EPS*(1+abs(g))),e,k,u,v,float(t)))
out.sort(reverse=True); print(b,'tried',n,'nan',nan,'beyond the allowance',sum(o[0]>1 for o in out)); [print('  %.3g times, error %.2e k=%d u=%.4g v=%.4g log %.6g'%o) for o in out[:5]]; print('  largest error',max(o[1] for o in out))
