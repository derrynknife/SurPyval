"""Likelihood-ratio bounds on sf with a limited share, beside a grid of this script's own. Seeds 20261228, 77."""
import numpy as np,surpyval as sp,warnings,time
rng=np.random.default_rng([20261228,77]); print(sp.__file__)
for k in range(12):
    nf,nr=int(rng.integers(3,8)),int(rng.integers(1,6)); xf=np.sort(np.round(rng.random(nf)*8+1,1)); xr=np.round(rng.random(nr)*12+2,1); x=np.r_[xf,xr]; c=np.r_[np.zeros(nf,int),np.ones(nr,int)]
    if xf[0]==xf[-1]: continue
    s=time.time()
    with warnings.catch_warnings(record=True) as Q:
        warnings.simplefilter("always"); M=sp.Uniform.fit(x,c=c,lfp=True); t=float(np.round((xf[0]+xf[-1])/2,2)); g=np.ravel(M.cb([t],method="lr"))
    s=time.time()-s
    wide=xf[-1]-xf[0]; A,B=np.meshgrid(xf[0]-np.r_[0,wide*np.geomspace(1e-3,20,220)],xf[-1]+np.r_[0,wide*np.geomspace(1e-3,20,220)]); A,B=A.ravel(),B.ravel()
    top=-9e9; lo,hi=1,0; grid=[]
    for p in np.r_[np.linspace(.01,1,250)]:
        l=nf*np.log(p/(B-A))
        with np.errstate(all="ignore"):
            for e in xr: l=l+np.log(1-p*np.clip((e-A)/(B-A),0,1))
        grid.append((p,l)); top=max(top,l.max())
    best=max(top,-M.neg_ll())
    for p,l in grid:
        ok=l>=best-3.841458821/2
        if ok.any(): S=1-p*np.clip((t-A[ok])/(B[ok]-A[ok]),0,1); lo,hi=min(lo,S.min()),max(hi,S.max())
    print(k,M.optimizer,"own best above fit",round(best+M.neg_ll(),5),"package",g.round(4),"own (inside of the truth)",round(lo,4),round(hi,4),"warned" if any("not confirmed" in str(q.message) for q in Q) else "",round(s,1),"s")
