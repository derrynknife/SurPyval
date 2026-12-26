"""The Exponential, b held at 0, v the age: each row's ceilings, two coefficients."""
import numpy as np, mpmath as mp, surpyval.utils.covering_laws as cl
np.seterr(all="ignore"); mp.mp.dps=40; inf=np.inf; n=bad=touch=0; worst=0
P=[(l,s,e,r) for l in(0.,.2,.5) for r in(.5,.9,1.,inf) if l<r for s in(0.,.2,.5,.9) for e in(.2,.5,.9,1.,inf)
   if l<=s<=e<=r and not(s==e and s<=l) and not(s==l and e==r)]
def row(l,s,e,r,mu):
    h=mp.exp(mp.mpf(float(mu))); f=lambda A,B:mp.mpf(1) if B==inf else -mp.expm1(-h*(B-A))
    H=h*(mp.mpf(s)-l)
    return -H+(mp.log(h) if s==e else mp.log(f(s,e)))-mp.log(f(l,r))
for seed in range(8):
  for kk,k in enumerate(P):
    rng=np.random.default_rng([seed,kk,57]); x=np.array([1.,rng.normal()])
    L=cl.LAWS["cloglog"](x[None],*(np.array([v]) for v in (*k,1.)))
    C=30; T=rng.normal(size=(C,1,2))*3+rng.normal(size=(C,3,2))*10.**rng.uniform(-3,1,(C,1,1))
    fin=np.ones((C,3),bool); nd=rng.integers(0,3,C)
    for j in range(2): fin[:,2-j]=nd<=j
    T=np.where(fin[...,None],T,rng.normal(size=T.shape)); b=np.zeros((C,3)); mu=(T@x)[...,None]
    W=rng.dirichlet(np.ones(3),C); W/=np.where(fin,W,0).sum(1)[:,None]
    for t in L.ceilings(mu,b,fin,W):
      for c in range(C):
        for q in range(2):
          w=W[c] if q==0 else rng.dirichlet(np.ones(3)*.5)
          w=np.where(fin[c],w/np.where(fin[c],w,0).sum(),w*10**rng.uniform(-1,1)*(q>0)+w*(q==0))
          m=float(w@T[c]@x); v=row(*k,m)
          if abs(m)>200 or not mp.isfinite(v): continue
          g=float(sum(mp.mpf(float(i))*mp.mpf(float(j)) for i,j in zip(w,t[c]))-v)+4e-16*(1+abs(m))*(1+abs(float(v)))
          n+=1; touch+=g<1e-9; bad+=g<0; worst=min(worst,g)
print("exponential",len(P),"kinds",n,"points",touch,"touch; below",bad,worst)
