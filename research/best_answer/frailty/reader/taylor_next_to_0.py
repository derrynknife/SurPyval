"""Theorem 19a's numbers in the code against integrals worked out here."""
import sys, numpy as np, mpmath as mp
from surpyval.univariate.regression.frailty import _inspected_variance_proof as I
np.seterr(all="ignore"); mp.mp.dps=30; first,last=map(int,sys.argv[1:3])
def logL(rows,phi,u):
    s=mp.mpf(0)
    for lo,hi,n in rows:
        H=lambda x: mp.exp(mp.mpf(float(phi[0]))+mp.mpf(float(phi[1]))*(mp.log(x)-MID))*u
        if lo==hi: s+=n*(mp.log(H(lo))-H(lo))
        elif hi==np.inf: s+= -n*H(lo)
        else:
            a=H(lo) if lo>0 else mp.mpf(0); s+=n*(-a+mp.log(-mp.expm1(a-H(hi))))
    return s
def mean(rows,phi,th,fam):
    nu=1/mp.mpf(th)
    if fam=="gamma": g=lambda w: nu*mp.log(nu)-mp.loggamma(nu)+nu*(w-mp.exp(w))
    else: g=lambda w: mp.log(nu/2/mp.pi)/2-nu*w*w/2
    f=lambda w: mp.exp(logL(rows,phi,mp.exp(w))+g(w))
    sd=mp.sqrt(th); # wide grid trapezoid, analytic integrand
    h=sd/40; L=int(14*40)
    if th>0.3: h=mp.mpf(1)/60; L=int(60*14)
    return h*mp.fsum(f(k*h) for k in range(-L,L))
bad=0;N=0;tight=[]
for seed in range(first,last):
    rng=np.random.default_rng([seed,19])
    k=rng.integers(1,4); rows=[]
    scale=10.**rng.choice([-9,-3,0,0,0,3,9])
    for _ in range(k):
        t=rng.choice(4); a=float(np.exp(rng.normal()))*scale; b=a*float(1+np.exp(rng.normal()*1.5)); n=float(rng.choice([1,1,1,2,.5]))
        rows.append([(a,a,n),(a,np.inf,n),(0.,a,n),(a,b,n)][t])
    lo,hi,n=(np.array(v) for v in zip(*rows)); K=len(rows)
    d=I.Data(lo,hi,n,np.zeros((K,0)),np.zeros(K,int),True); MID=mp.mpf(d.middle)
    phi=np.array([rng.normal()*1.2,np.exp(rng.normal()*.5)])
    spread=10.**rng.uniform(-3,-.3)
    corners=phi+spread*np.array([[1,0],[-.5,.8],[-.5,-.8]])*np.array([1,phi[1]*.9])
    for fam in ("gamma","lognormal"):
        th1=float(rng.choice([1.,.3,.1,.05,.01,1e-3,1e-5])); 
        for name,C in (("point",phi[None]),("cell",corners)):
            x,y=I._taylor(d,fam,C,th1)
            for th in (th1,th1*.6,th1*.1):
                w=rng.dirichlet(np.ones(len(C))); p=w@C
                rr=[tuple(r) for r in rows]
                l1=mp.exp(logL(rr,p,mp.mpf(1))); m=mean(rr,p,th,fam)
                ratio=(m/l1-1)/th; N+=1
                if ratio>mp.mpf(float(x[0]))+1e-9*(1+abs(ratio)) or ratio<mp.mpf(float(y[0]))-1e-9*(1+abs(ratio)):
                    bad+=1
                    if bad<5: print("OUT",seed,fam,name,th,th1,float(ratio),x,y,rr,p)
                if name=="point" and th==th1: tight.append(float(x[0]-y[0]))
print("samples",N,"outside",bad,"width of bounds: median %.3g least %.3g"%(np.median(tight),min(tight)))
