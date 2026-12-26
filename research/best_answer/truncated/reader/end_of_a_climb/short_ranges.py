"""law_above says a law is above the ceiling: is that law?  Failures known to
short ranges, flat LogNormal.  One running unit's age is moved until the slope is
next to 0 (from below or above).  The likelihood in 60 digits."""
import numpy as np, mpmath as mp, surpyval.utils.windowed_maximum_proof as W, surpyval.utils.law_above_the_limit as A
from surpyval.utils.windowed_maximum_proof import Seen
np.seterr(all="ignore"); mp.mp.dps=60; M=mp.mpf; INF=np.inf
def lS(u): 
    if u<200: return mp.log(mp.erfc(u/mp.sqrt(2))/2)
    v=1/u**2; t=M(1);S=M(0)
    for j in range(1,40): S+=t; t*=-(2*j-1)*v
    return -u*u/2-mp.log(u*mp.sqrt(2*mp.pi))+mp.log(S)
def gain(S,eta,b):
    """L(k,b)-f(k) in 60 digits, at the code's own eta"""
    q=M(b); R=mp.sqrt(q); g=M(0)
    for i in range(len(S.n)):
        h=M(float(eta[i])); s,l=M(float(S.s[i])),M(float(S.l[i])); d=lS((h+q*s)/R)-lS((h+q*l)/R)+(s-l)*h
        if np.isfinite(S.e[i]):
            e=M(float(S.e[i])); d+=mp.log(-mp.expm1(lS((h+q*e)/R)-lS((h+q*s)/R)))-mp.log(-mp.expm1(-h*(e-s)))
        g+=int(S.n[i])*d
    return g
said=false=0; out=[]
for seed in range(300):
    r=np.random.default_rng([seed,92]); wd=10.**-int(r.integers(3,8)); m=4; X=np.r_[np.tile([[1.,0]],(m,1)),np.tile([[1.,1]],(m,1))]
    s=np.round(r.random(2*m)*.8+.1,3); l=np.round(s*r.random(2*m)*.9,3); run=np.arange(2*m)%m==m-1; e=np.where(run,INF,s+wd)
    def mk(a): 
        t=s.copy(); t[m-1]=a; t[2*m-1]=1.; return Seen(t,e,np.minimum(l,t-.05),np.full(2*m,INF),X,np.ones(2*m),1e-10,0.)
    def T(a):
        S=mk(a); v=W._flat_probit(S); return None if v is None or v[1] is None else (W._slope(S,"probit",v[1].k)[0],S,v)
    lo,hi=.06,1.; a_,b_=T(lo),T(hi)
    if a_ is None or b_ is None or a_[0]*b_[0]>0: continue
    for _ in range(40):
        c=(lo+hi)/2; t=T(c)
        if t is None: break
        if t[0]*a_[0]>0: lo=c
        else: hi=c
    if t is None: continue
    for d in np.r_[0,10.**-np.arange(15,9,-1.),-10.**-np.arange(15,9,-1.)]:
        t=T(c+d)
        if t is None: continue
        sl,S,(v,at)=t; eta=S.X@at.k; ceil=at.ceiling(v); f0=v
        way=W._flat(S,"probit")
        if way is None or not way.rises: continue
        said+=1
        for j in range(24):
            b=4.**-j; tm,sz=A._gathered(S,eta,b)
            if S.n@tm>ceil+1e-12*(S.n@sz): break
        g=gain(S,eta,b)
        if g<=1.5*at.missing: false+=1; out.append((seed,wd,"slope",sl,"b",b,"claimed gain",float(S.n@tm-v),"true",float(g)))
print("said to rise",said,"by a law that is not above",false); [print(" ",*o) for o in out[:6]]
