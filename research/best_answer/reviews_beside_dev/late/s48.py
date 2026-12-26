import numpy as np,warnings,surpyval as sp; warnings.simplefilter("ignore")
s=48; r=np.random.default_rng([9060,s]); G=int(r.integers(3,8)); k=r.integers(1,4,G); g=np.repeat(np.arange(G),k); m=g.size; u=r.gamma(1,1,G)[g]; tl=np.where(r.random(m)<.5,1.,0.); x=np.round(tl+3*(r.exponential(1,m)/u)**.7+.05,1 if s%2 else 0)+.1; c=(r.random(m)<.2).astype(int); Z=r.integers(0,2,(m,1))*1.
M=sp.WeibullFrailty.fit(x,Z=Z,c=c,groups=g,tl=tl); print(M.params,-M._neg_ll,M.maximum); print("x",x.tolist(),"c",c.tolist(),"tl",tl.tolist(),"g",g.tolist(),"Z",Z.ravel().tolist())
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter; from scipy.optimize import minimize
f=FrailtyFitter.create(sp.Weibull,"gamma"); D=M._fit_data; nl=lambda v:(lambda y:y if np.isfinite(y) else 1e9)(float(f._neg_ll_of(np.r_[np.exp(np.clip(v[:2],-60,60)),v[2:-1],np.exp(np.clip(v[-1],-25,25))],D,1)))
for th in (-8,-2,0,1,2,3,4,6,10):
    b=min((minimize(lambda v:nl(np.r_[v,th]),q,method="Nelder-Mead",options=dict(maxiter=4000,maxfev=4000,xatol=1e-9,fatol=1e-11)) for q in ([1.,0.,0.],[2.,1.,0.],[1.,1.5,-1])),key=lambda a:a.fun); print("theta %.3g best %.5f at"%(np.exp(th),-b.fun),np.exp(b.x[:2]).round(4),b.x[2].round(3))
