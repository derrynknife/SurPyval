import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from scipy.optimize import minimize
from laws import mine,my_process
np.seterr(all="ignore")
r=np.random.default_rng(2026); n=40
x=np.round(r.weibull(1.8,n)*10+1,2); c=(np.arange(n)%4==0).astype(int)
def best(D,x,c,p0):
    f=lambda p: -np.where(c==0,D.log_df(x,*p),D.log_sf(x,*p)).sum()
    g=lambda u: (lambda v: v if np.isfinite(v) else 1e10)(f([u[0]]+[np.exp(k) for k in u[1:]]) if D.name in("LogNormal","Normal") else f(np.exp(u)))
    out=None
    for s in range(30):
        u0=np.array([p0[0]]+[np.log(k) for k in p0[1:]]) if D.name in("LogNormal","Normal") else np.log(p0)
        q=minimize(g,u0+np.random.default_rng(s).normal(size=len(p0))*.7,method="Nelder-Mead",options=dict(maxiter=4000,xatol=1e-8,fatol=1e-10))
        if out is None or q.fun<out: out=q.fun
    return -f(p0),-out
for q in ("LogNormal","Exponential","Normal","InverseGaussian"):
    for name,cc in (("exact",0*c),("censored",c)):
        D=mine(q); m=D.fit(x,c=cc); a=best(D,x,cc,np.asarray(m.params,float)); print(q,name,m.maximum,np.round(m.params,3),"ll at fit %.3f, higher %.3f"%a)
for q in ("HPP","CrowAMSAA"):
    D=my_process(q); t=np.sort(np.round(r.random(12)**.7*30,2)); m=D.fit(np.r_[t,31],c=[0]*12+[1])
    ll=lambda p: float(np.sum(np.log(D.iif(t,*p)))-D.cif(31.,*p)); p=np.asarray(m.params,float)
    o=max((ll(p*np.exp(np.random.default_rng(s).normal(size=p.size)*1.2)) for s in range(20000)))
    print(q,m.maximum,p,"ll at fit %.3f, higher %.3f"%(ll(p),o))
