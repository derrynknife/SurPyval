import time,warnings,numpy as np, surpyval as sp
from collections import Counter
from scipy.optimize import minimize
from surpyval.univariate.regression import _measure_proof as M
from surpyval.univariate.regression.rank_aft.rank_aft import smoothed_gehan
np.seterr(all="ignore"); warnings.simplefilter("ignore")
rng=np.random.default_rng(3); t0=time.time(); C=Counter(); bad=[]; res=0.; mx=0.
i=0
while time.time()-t0<50:
    i+=1; n=int(rng.integers(6,40)); q=int(rng.integers(1,3)); Z=rng.normal(size=(n,q)) if i%3 else rng.integers(0,3,(n,q)).astype(float)
    x=np.exp(rng.normal(0,rng.choice([.01,1,4]),n)+(rng.choice([0,1,30])*Z[:,0])); c=(rng.random(n)<rng.choice([0,.5])).astype(int)
    try: m=sp.RankAFT.fit(x,Z,c=c)
    except Exception as e: C["gehan refused "+type(e).__name__]+=1
    else:
        r=M.rank_aft_gap(m)
        C["gehan "+str(r is not None and r.above is not None)]+=1
        if r and r.above is not None and not np.isnan(r.loss):
            Y,de,ZZ,w=m._data; k=~np.isnan(m.beta); f=lambda g:smoothed_gehan(g,Y,de,ZZ[:,k],w,m._smoothing)[0]
            sd=np.sqrt(np.diag(np.atleast_2d(m._smoothing)))
            b=min((minimize(f,-m.beta[k]+rng.normal(size=k.sum())*s*sd,method="Nelder-Mead",options=dict(xatol=1e-10,fatol=1e-15,maxiter=250)).fun for s in (.1,5)))
            if b<r.loss-r.above-1e-11*(1+abs(r.loss)): bad.append(("gehan",x.tolist(),Z.tolist(),c.tolist(),r,b))
    if i%4==0:
        try: m=sp.QuantileRegression.fit(x,Z,c=c); f=m.maximum_check(); C["qr "+f.status]+=1; mx=max(mx,f.gap or 0)
        except Exception as e: C["qr "+type(e).__name__]+=1
    if i%4==1 and len(set(Z[:,0]))<6 and q==2:
        try:
            m=sp.CoxAalen.fit(x,Z,c=c,additive=[0]) ; f=m.maximum_check(); C["ca "+f.status]+=1
        except Exception as e: C["ca "+repr(e)[:70]]+=1
print("reg",dict(C),"largest qr gap",mx,"bad",len(bad)); [print(b) for b in bad[:2]]
