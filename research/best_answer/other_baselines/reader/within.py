"""best_within on likelihoods without a peak inside very wide limits: does it
return a place as a peak?  Exponential PH, group 1 never fails; from beta = 0 and
from places along the run-off."""
import numpy as np, autograd.numpy as anp, warnings
from surpyval.univariate.regression._user_bounds import best_within
warnings.simplefilter("ignore")
Z=np.array([[0.],[1.]]); maps=(lambda p: np.r_[np.log(p[0]),p[1]], lambda u: anp.array([anp.exp(u[0]),u[1]]))
for N in (1e2,1e4,1e5,1e6,1e7,1e8,1e10):
    D,T0,T1=.5*N,N,N
    f=lambda lam,b: -D*anp.log(lam)+lam*(T0+T1*anp.exp(b))
    got=[]
    for b0 in (0.,-5.,-10.,-13.,-16.,-20.,-25.):
        w=best_within(f,np.array([.4,b0]),((0,None),(-1e8,1e8)),1,maps,(),Z)
        got.append(None if w is None else (round(float(w.params[1]),2),"missing %.2g"%(w.neg_ll-(D-D*np.log(D/T0))),w.on))
    print("units %.0e"%N,got)
