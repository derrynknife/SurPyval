import time,numpy as np, warnings; warnings.simplefilter("ignore")
from surpyval.univariate.regression.proportional_hazards import _case_cohort_exists as e, case_cohort as cc
import surpyval as sp
rng=np.random.default_rng(71300)
for nc,ns,p,sh in((200,100,3,0),(1000,300,6,0),(1000,300,6,1),(3000,1000,10,0),(3000,1000,4,1)):
    Zc=rng.normal(size=(nc,p)); Zs=rng.normal(size=(ns,p))
    if sh: Zc[:,0]=rng.random(nc)<.02; Zs[:,0]=0; Zc[:,1]=Zc[:,0]+Zc[:,1]; Zc[:,0]=0; Zc[:,1]=np.where(rng.random(nc)<.5,9,Zs[:,1].max()-1e-3); 
    x=rng.exponential(size=nc+ns); x[nc:]+=.3; x[-1]=99
    rows=dict(x=np.r_[x[:nc],x[nc:]],tl=np.zeros(nc+ns),Z=np.r_[Zc,Zs],w=np.ones(nc+ns),rho=np.r_[np.zeros(nc),np.ones(ns)])
    t=time.time(); f=e.runoff_of_the_sum(rows); print(nc,ns,p,sh,None if f is None else f,round(time.time()-t,2))
# level covariates (V-errors): is my rank of L the reason? units: far apart
x=np.array([4,7,2,8,1,6,3,5.]);c=np.array([1,1,0,0,0,0,0,0]);sub=np.arange(8)<5;z=np.array([0,2,2,2,0,2,3,3.])
for a,b in((1e-6,0),(1e6,0),(1,1e6),(.1,.3),(1/3,0)):
    for extra in(0,1):
        Z=(z*a+b)[:,None] if not extra else np.c_[z*a+b,z*a+np.arange(8)%2]
        try: f=sp.CoxPH.fit_case_cohort(x,Z,sub,40,c=c,method="self-prentice"); print(a,b,extra,f.maximum,f.beta)
        except Exception as E: print(a,b,extra,type(E).__name__,str(E)[:130])
