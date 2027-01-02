"""Theorem 3: how often the best single Weibull is itself a top among the mixtures of two, on data from one Weibull and from two."""
import numpy as np
from scipy.optimize import brentq
def signs(y):
    f=lambda b:1/b+y.mean()-(y*np.exp(b*(y-y.max()))).sum()/np.exp(b*(y-y.max())).sum()
    b=brentq(f,1e-3,1e4); a=np.log(np.exp(b*(y-y.max())).mean())/b+y.max(); z=b*(y-a); x=np.exp(z)
    g=np.array([1/b+y*(1-x),x-1]); H=np.array([[-1/b**2-y*y*x,y*x],[y*x,-x]]); Q=(g[:,None]*g[None]+H).sum(2); s=np.array([b,1.]); return np.linalg.eigvalsh(Q*np.outer(s,s))
R=np.random.default_rng(1)
for N in (10,50,500):
    for two in (False,True):
        n=0
        for _ in range(400):
            y=np.log(R.weibull(2,N))
            if two: y[:N//2]+=1.5
            n+=signs(y)[1]<0
        print("units",N,"two Weibulls" if two else "one Weibull ","a top in",n,"of 400")
