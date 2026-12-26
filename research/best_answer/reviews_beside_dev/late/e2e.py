import numpy as np,warnings,surpyval as sp,collections; warnings.simplefilter("ignore")
from scipy.optimize import minimize
C=collections.Counter()
for s in range(60):
    r=np.random.default_rng([9060,s]); G=int(r.integers(3,8)); k=r.integers(1,4,G); g=np.repeat(np.arange(G),k); m=g.size; u=r.gamma(1,1,G)[g]; tl=np.where(r.random(m)<.5,1.,0.); x=np.round(tl+3*(r.exponential(1,m)/u)**.7+.05,1 if s%2 else 0)+.1; c=(r.random(m)<.2).astype(int); Z=r.integers(0,2,(m,1))*1. if s%3==0 else None
    F=[sp.WeibullFrailty,sp.ExponentialFrailty][s%2]
    try: M=F.fit(x,Z=Z,c=c,groups=g,tl=tl)
    except Exception as e: C["REF "+str(e)[:50]]+=1; continue
    ex=M.maximum_exists; C[ex,M.maximum]+=1
    if ex is not True: continue
    D=M._fit_data; nb=0 if Z is None else 1; kd=len(M.dist_params)
    from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
    f=FrailtyFitter.create(M.dist,"gamma"); nl=lambda v:(lambda y:y if np.isfinite(y) else 1e9)(float(f._neg_ll_of(np.r_[np.exp(np.clip(v[:kd],-60,60)),v[kd:-1],np.exp(np.clip(v[-1],-25,25))],D,nb)))
    p=np.asarray(M.params,float); best=min(minimize(nl,np.r_[np.log(p[:kd])+a,np.nan_to_num(p[kd:-1]),q],method="Nelder-Mead",options=dict(maxiter=3000,maxfev=3000,xatol=1e-8,fatol=1e-10)).fun for a in (0,np.r_[-6.,np.ones(kd-1)],np.r_[6.,np.zeros(kd-1)]) for q in (-6,0,3,10))
    if best<M._neg_ll-1e-5: C["better point found"]+=1; print(s,M.maximum,p,-M._neg_ll,-best)
print(*C.items(),sep="\n")
