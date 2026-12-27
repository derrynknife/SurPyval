import sys,json,time,warnings,numpy as np,surpyval as sp,mpmath as mp; sys.path.insert(0,"../wt"); from back import data; warnings.simplefilter("ignore")
from scipy.optimize import minimize
from surpyval.univariate.regression import _rare_groups as G; from surpyval.univariate.regression.kinds import *
for s,F,lg in ((5073,sp.PO(sp.LogNormal),1),(5085,sp.PO(sp.Normal),0)):
    k,_=data(s); m=F.fit(**k); p=np.array(m.params); f=lambda q:float(m.model.neg_ll(m.data,*q)) if q[1]>0 else 1e9
    h=1e-4*np.maximum(1,np.abs(p)); E=np.diag(h); H=np.array([[(f(p+a+b)-f(p+a-b)-f(p-a+b)+f(p-a-b))/4 for a in E] for b in E])
    r=minimize(f,p,method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-12,maxiter=9000,maxfev=9000)); print(s,m.maximum,p,f(p),"bends (scaled)",np.linalg.eigvalsh(H)/1e-8,"gain",f(p)-r.fun)
for n,d in ((300,2),(3000,2),(3000,6),(20000,3)):
    r=np.random.default_rng([n,d,24]); Z=r.normal(size=(n,d)); x=10*r.weibull(2,n)*np.exp(-Z@np.full(d,.2)); tr=np.where(r.random(n)<.8,x*r.uniform(1.01,2,n),np.inf)
    D=sp.SurpyvalData(x=x,tr=tr); D.add_covariates(Z)
    for kind,dist in ((PROPORTIONAL_HAZARD,sp.Weibull),(PROPORTIONAL_ODDS,sp.LogLogistic)):
        t=time.time(); o=G.better_answer(kind,dist,D,np.r_[1e6,.7,np.full(d,2.)]); t=time.time()-t
        t2=time.time(); m=(sp.WeibullPH if dist is sp.Weibull else sp.PO(sp.LogLogistic)).fit(x=x,Z=Z,tr=tr); print(n,d,dist.name,"search",round(t,2),"s; a whole ordinary fit",round(time.time()-t2,2),o and o.log_likelihood+m.neg_ll(),m.maximum,flush=True)
