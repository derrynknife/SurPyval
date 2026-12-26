"""Each row's ceilings against its own likelihood in 40 digits, computed here
from the definition. python each_ceiling.py LAW FIRST LAST"""
import sys
from collections import Counter
import numpy as np
import mpmath as mp
import surpyval.utils.covering_laws as cl
np.seterr(all="ignore"); mp.mp.dps=40
law,first,last=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
inf=np.inf
def row(l,s,e,r,mu,b):
    mu,b=mp.mpf(float(mu)),mp.mpf(float(b))
    if law=="logit":
        F=lambda v: mp.mpf(0) if v==-inf else mp.mpf(1) if v==inf else 1/(1+mp.exp(-(mu+b*v)))
        G=lambda v: 1-F(v) if v in(-inf,inf) else 1/(1+mp.exp(mu+b*v))
        P=lambda A,B: (G(A)-G(B)) if (B==inf or (A!=-inf and mu+b*A>=0)) else F(B)-F(A)
        d=lambda v: b*F(v)*G(v)
    elif law=="cloglog":
        H=lambda v: mp.mpf(0) if v==-inf else mp.exp(mu+b*v)/b
        P=lambda A,B: mp.exp(-H(A))*(1 if B==inf else -mp.expm1(H(A)-H(B)))
        d=lambda v: mp.exp(mu+b*v-H(v))
    else:
        t=mp.sqrt(b); z=lambda v: v if abs(v)==inf else (mu+b*v)/t
        Q=lambda z: mp.mpf(1) if z==-inf else mp.mpf(0) if z==inf else mp.erfc(z/mp.sqrt(2))/2
        def P(A,B):
            a,c=z(A),z(B)
            if a!=-inf and a>0: return Q(a)-Q(c)
            return Q(-c if c!=inf else -inf)-Q(-a if a!=-inf else inf)
        d=lambda v: t*mp.exp(-z(v)**2/2)/mp.sqrt(2*mp.pi)
        k=mp.exp(0)
    top=d(s) if s==e else P(s,e)
    return mp.log(top)-mp.log(P(l,r))
# all kinds of row
g=[0,.2,.5,.9,1.]
kinds=[]
for l in (-inf,0.,.2,.5):
    for r in (.5,.9,1.,inf):
        if l>=r: continue
        for s in (-inf,0.,.2,.5,.9,1.):
            for e in (.2,.5,.9,1.,inf):
                if not(l<=s<=e<=r) or (s==e and s<=l) or (s==l and e==r): continue
                kinds.append((l,s,e,r))
count=Counter(); worst=0; bad=0
near=[0]; o=cl._HazardPlanes._by_a_line
def w(self,H):
    x=o(self,H); near[0]+=int((x!=0).any((1,)).sum()); return x
cl._HazardPlanes._by_a_line=w
best=[0]; o2=cl._HazardPlanes.at_the_best
def w2(self,rows):
    x=o2(self,rows); best[0]+= 0 if x is None else int((x!=rows).any(1).sum()); return x
cl._HazardPlanes.at_the_best=w2
for seed in range(first,last):
  for kk,(l,s,e,r) in enumerate(kinds):
    rng=np.random.default_rng([seed,kk,31])
    L=cl.LAWS[law](np.ones((1,1)),*(np.array([v]) for v in (l,s,e,r,1.)))
    C=24; d=2
    mid=np.c_[rng.normal(size=C)*3,np.exp(rng.normal(size=C)*1.5)]
    size=10.**rng.uniform(-3,1,C)
    T=mid[:,None]+rng.normal(size=(C,3,2))*size[:,None,None]
    T[...,1]=np.abs(T[...,1])
    zero=rng.random((C,3))<.3; T[...,1]=np.where(zero,0,T[...,1])
    T[:,:,0]+=np.where(rng.random(C)<.3,rng.uniform(0,30,C),0)[:,None]
    fin=np.ones((C,3),bool); nd=rng.integers(0,3,C)
    for c in range(C):
        for j in range(nd[c]):
            fin[c,2-j]=False
            T[c,2-j]=[rng.choice([-1,1])*rng.random(),rng.choice([0,rng.random()])]
    mu,b=T[...,:1],T[...,1]
    W=rng.dirichlet(np.ones(3)*.7,C); W/=np.where(fin,W,0).sum(1)[:,None]
    planes=L.ceilings(mu,b,fin,W)
    if law=="cloglog" : pass
    for t in planes:
      for c in range(C):
        if np.abs(t[c]).max()>1e100: count["none"]+=1; continue
        for k in range(3):
            w0=W[c].copy() if k==0 else rng.dirichlet(np.ones(3)*.5)
            if k==1: w0=.98*W[c]+.02*w0
            w0=np.where(fin[c],w0/np.where(fin[c],w0,0).sum(),w0*(1 if k<2 else 10**rng.uniform(-1,3)))
            p=w0@T[c]
            if not p[1]>1e-12: continue
            try: v=row(l,s,e,r,*p)
            except (ZeroDivisionError,ValueError): count["no value"]+=1; continue
            if not mp.isfinite(v): count["no value"]+=1; continue
            top=sum(mp.mpf(float(x))*mp.mpf(float(y)) for x,y in zip(w0,t[c]))
            # rounding of the member itself
            gap=float(top-v)+4e-16*(abs(p[0])+p[1]+(p[0]**2/p[1] if law=="probit" else 0))*(1+max(0,abs(float(v)) if s==e else 0))
            count["points"]+=1
            if gap<1e-9: count["touch"]+=1
            worst=min(worst,gap)
            if gap<0:
                bad+=1
                if bad<6: print("BELOW",(l,s,e,r),gap,float(v),T[c].tolist(),fin[c],w0)
print(law,len(kinds),"kinds",dict(count),"bad",bad,"worst",worst,"lemma7c",near[0],"lemma9",best[0])
