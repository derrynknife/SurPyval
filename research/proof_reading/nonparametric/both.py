import warnings,numpy as np,surpyval as sp,sys
from collections import Counter
r=np.random.default_rng(8);C=Counter();sh=0
for k in range(60):
    N=[8,20,60,300][k%4];T=r.weibull(1.5,N)*10+.1;w=r.integers(1,5,N);xl=np.floor(T/w)*w;xr=(xl+w).astype(float);ex=r.random(N)<.3;xl=np.where(ex,np.round(T,1),xl);xr=np.where(ex,xl,xr)
    tl=np.where(r.random(N)<.5,-np.inf,np.floor(xl)-r.integers(1,4,N));tl=np.where(tl<=0,-np.inf,tl);tr=np.where(r.random(N)<.5,np.inf,np.ceil(xr)+r.integers(0,6,N))
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try:m=sp.Turnbull.fit(xl=xl,xr=xr,tl=tl,tr=tr,turnbull_estimator="Kaplan-Meier")
        except Exception as e:C[N,type(e).__name__]+=1;continue
    s=[str(x.message)[:95] for x in W];C[N,m.npmle,getattr(m,"maximum",None),"|".join(s)[:95]]+=1
for a,b in sorted(C.items(),key=str):print(b,a)
