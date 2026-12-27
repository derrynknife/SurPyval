"""The steps of CompleteWeibull.lean in plain numbers beside a bracketed root, and Weibull.fit. Seed 99700, fixed first."""
import numpy as np, warnings; warnings.simplefilter('ignore')
from scipy.optimize import brentq
import surpyval as sp
r=np.random.default_rng(99700);most=0;pas=0;bnd=0;below=0;dif=0
for t in range(3000):
    m=int(r.integers(2,40));x=np.exp(r.normal(0,1)*3+r.weibull(1.,m)*r.exponential(2)) if t%2 else r.weibull(np.exp(r.normal()),m)
    n=r.integers(1,5,m).astype(float) if t%3 else np.exp(r.normal(0,2,m))
    u=np.log(x);u=u-(n*u).sum()/n.sum()
    if np.ptp(u)<1e-3: continue
    P=lambda b:(n*np.exp(b*u-b*u.max())*(b*u-1)).sum()
    M=u.max();lo,hi=1/M,(1+np.log(n.sum()/n[u.argmax()]))/M;root=brentq(P,lo*(1-1e-9),hi*(1+1e-9),xtol=1e-15,rtol=1e-14)
    bnd+=not(lo<=root*(1+1e-9) and root<=hi*(1+1e-9))
    b=1.2825/np.sqrt((n*u*u).sum()/n.sum());k=0
    if P(b)<0:
        e=n*np.exp(b*u-b*M);b=e.sum()/(e*u).sum();below+=b<root*(1-1e-12)
    while k<200:
        e=n*np.exp(b*u-b*M);new=b-(e*(b*u-1)).sum()/(b*(e*u*u).sum());k+=1
        pas+=new<root*(1-1e-11) or new>b*(1+1e-11)
        if abs(new-b)<1e-13*b:break
        b=new
    most=max(most,k)
    if t%20==1 and t%3:
        fits=globals().get("fits",0)+1
        f=sp.Weibull.fit(x,n=n.astype(int));dif=max(dif,abs(f.params[1]/b-1))
print("fits compared",fits,"|",'root outside its bounds',bnd,'| a first step still below',below,'| a step past the root or up',pas,'| most steps',most,'| against Weibull.fit',dif)
