"""Halley's step from q <= 1/4: the next q over q. Seed 94003, fixed first."""
import numpy as np
from surpyval.univariate.parametric.fitters import direct_shape as W
r=np.random.default_rng(94003);w=[0,0]
for t in range(60000):
    k=int(r.integers(1,7));u=r.normal(0,np.exp(r.normal(0,1)),k);L=np.exp(r.normal(0,1.5,k));n=10**r.uniform(0,r.choice([1,6]),k)
    st=t%2;
    if st:L[0]=np.inf;n[0]=1
    b=np.exp(r.normal(0,1.5));fin=np.where(np.isfinite(L),u-L,u);R=max(u)-min(fin.min(),u.min())
    if R<=0:continue
    one=lambda b,sh:W._look_late((u-sh)[None],n[None],np.array([max(u-sh)]),np.array([b]),L)
    a=one(b,0.);K=lambda b:R+(6/b if st else 0);sig=float(a.second[0]);m=float(a.mean[0]);sh=m-r.choice([-1,1])*.25*r.random()*sig/K(b)
    a=one(b,sh);q=K(b)*abs(a.mean[0])/a.second[0]
    if not 1e-3<q<=.2501:continue
    nb=float((b*W._factor(np.array([b]),a) if st else b-W._step(a))[0])
    if not(np.isfinite(nb)and(nb>0 or not st)):w[st]=max(w[st],99);continue
    a2=one(nb,sh);w[st]=max(w[st],K(nb)*abs(a2.mean[0])/a2.second[0]/q)
print('next q over q at most: all late',w[0],'some from the start',w[1])
