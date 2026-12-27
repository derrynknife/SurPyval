"""The first fit (62 units): best over location and scale at each skewness d of
 z=log(1+d(x-m)/s)/d (d=0 the Normal, d>0 a LogNormal with an offset), and at p<1."""
import numpy as np,sys,warnings,surpyval as sp; from scipy.optimize import minimize; from scipy.special import log_ndtr,ndtr
from surpyval.tests.univariate.parametric.test_lr_other_fit import ENTERED as X,_fit
np.seterr(all="ignore"); warnings.simplefilter("ignore")
tr=np.full(62,np.inf); tr[[0,8,12,14,25,28,34,44,51,54,55]]=13.31; c=(X==14.449).astype(int)
def nll(m,s,d,p=1.):
    # z increasing in x; below the offset F=0
    def z(x): 
        if d==0: return (x-m)/s
        w=1+d*(x-m)/s; return np.where(w>0,np.log(np.where(w>0,w,1))/d,-np.inf)
    F=lambda x:p*ndtr(z(x)); f=np.log(p)-z(X)**2/2-.5*np.log(2*np.pi)-np.log(s)-(np.log1p(d*(X-m)/s) if d else 0)
    SX=log_ndtr(-z(X)) if p==1 else np.log1p(-F(X)); S0=log_ndtr(-z(6.97)) if p==1 else np.log1p(-F(6.97))
    ev=np.where(c==0,f,SX); r=np.isfinite(tr)
    win=np.where(r,np.log(p)+(gap(z(6.97),z(13.31))),S0)
    v=-(ev-win).sum(); return v if np.isfinite(v) else 1e10
def gap(a,b):
    # log(Phi(b)-Phi(a)) in the tail that keeps the digits
    if a>0: a,b=-b,-a
    return log_ndtr(b)+np.log1p(-np.exp(log_ndtr(a)-log_ndtr(b)))
def best(d,p=1.):
    return min((minimize(lambda u:nll(u[0],np.exp(u[1]),d,p),[a,b],method="Nelder-Mead",options=dict(xatol=1e-10,fatol=1e-12,maxiter=6000)) for a in(-100,-30,0,8,12,20) for b in(-8,-4,-1,1,2,4)),key=lambda r:r.fun)
M=_fit("LogNormal",X,c=c,tl=6.97,tr=tr,lfp=True); print("fit",M.maximum,M.neg_ll(),M.params,M.gamma,M.lfp_p)
for d in (0,1e-5,1e-4,1e-3,1e-2,.03,.1,.2,.3,.5,.7,1,1.5,2.5,4,8,20): r=best(d); print("d",d,r.fun,r.x[0],np.exp(r.x[1]))
for p in (.999,.95,.8,.6): print("p",p,[round(best(d,p).fun,6) for d in(0,1e-3,.1,.3,1)])
