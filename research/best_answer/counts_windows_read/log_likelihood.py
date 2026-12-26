"""Rounding allowance: random points, long counts, big a. seed fixed."""
import sys,numpy as np, mpmath as mp
from ref import loglik
from surpyval.univariate.parametric import _negative_binomial_windows as nbw
part=int(sys.argv[1]); rng=np.random.default_rng([771,part])
worst=[]; bad=0; nan=0; tot=0
import time; t0=time.time()
while time.time()-t0<50:
    L=int([5,60,400,2900][part%4])
    k=4; low=np.where(rng.random(k)<.6,rng.integers(1,L+1,k),0).astype(float)
    high=np.where(rng.random(k)<.4,np.minimum(low+rng.integers(1,L+1,k),2999),np.inf)
    y=np.minimum(low+rng.integers(0,L//2+2,k),np.where(np.isinf(high),2900,high))
    y=np.maximum(y,low)
    kind=rng.random(k); first=np.where(kind<.3,low,y); last=np.where((kind>.3)&(kind<.6),high,y)
    n=rng.integers(1,5,k).astype(float)
    if not np.any((first>low)|(last<high)): continue
    rows=list(zip(first,last,low,high,n)); R=nbw._Rows(first,last,low,high,n)
    u=np.array([rng.uniform(-30,np.log(L)+1.5)]); v=np.array([-np.exp(rng.uniform(-18,3.4))])
    val,off=R.at(u,v); tot+=1
    if not np.isfinite(val[0]): nan+=1; continue
    with mp.workdps(50): a=mp.exp(mp.mpf(float(u[0]))); q=mp.exp(mp.mpf(float(v[0])))
    with mp.workdps(100): a=mp.exp(mp.mpf(float(u[0]))); q=mp.exp(mp.mpf(float(v[0])))
    ex=loglik(rows,a,q)
    if ex is None: continue
    err=abs(float(mp.mpf(float(val[0]))-ex)); r=err/off[0]
    if r>1: bad+=1
    worst.append((r,err,float(off[0]),float(u[0]),float(v[0]),rows))
worst.sort(key=lambda z:-z[0])
print("part",part,"L",L,"points",tot,"nan",nan,"beyond allowance",bad,"max err",max(w[1] for w in worst))
for w in worst[:3]: print("  ratio %.3g err %.3g off %.3g u %.4g v %.4g"%w[:5],[tuple(map(float,r)) for r in w[5]])
