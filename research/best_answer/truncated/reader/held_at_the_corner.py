import sys,numpy as np,mpmath as mp
import surpyval.utils.windowed_maximum_proof as W
from surpyval.utils.windowed_maximum_proof import Seen
np.seterr(all="ignore"); mp.mp.dps=40; INF=np.inf
def sample(seed):
    rng=np.random.default_rng([seed,72]); G=int(rng.integers(3,5)); m=2; apart=2.**-rng.integers(3,20)
    base=np.round(rng.normal(size=(G,G)),1); base[:,0]=1
    X=base.copy(); X[1]=X[0]+apart*np.r_[0,np.round(rng.normal(size=G-1),1)]
    if G>4 and rng.random()<.5: X[2]=X[0]+apart*np.r_[0,np.round(rng.normal(size=G-1),1)]
    g=np.repeat(np.arange(G),m); N=g.size; n=np.round(10**rng.uniform(0,rng.choice([3,6]),N))
    s=np.round(rng.random(N)**rng.choice([1,3]),3)+.005; s/=s.max(); l=np.round(s*rng.random(N),3)*.95
    failed=rng.random(N)<rng.choice([1.,.6])
    for j in range(G): failed[np.flatnonzero(g==j)[0]]=True
    return X,g,n,s,l,failed,apart
def exact(g,n,s,l,f):
    M=lambda v: mp.mpf(float(v)); up=dn=mp.mpf(0)
    for j in range(g.max()+1):
        I=np.flatnonzero(g==j); q=mp.fsum(M(n[i]) for i in I if f[i])/mp.fsum(M(n[i])*(M(s[i])-M(l[i])) for i in I)
        for i in I:
            if f[i]: up+=M(n[i])*(M(s[i])/q+1/q**2)
            dn+=M(n[i])*((M(s[i])**2-M(l[i])**2)/2+(M(s[i])-M(l[i]))/q)
    return float((up-dn)/(up+dn))
X,g,n,s,l,f,ap=sample(int(sys.argv[1])); S=Seen(s,np.where(f,s,INF),l,np.full(g.size,INF),X[g],n,1e-10,0.)
print("rates",np.bincount(g,n*f)/np.bincount(g,n*(s-l)),"g",g,"n",n,"f",f); print("X",X.tolist())
o=W._top; c=W._climb
def spy(F,k):
    t=o(F,k); print("  size",k.size,"start",F(k)[0],"_climb",None if c(F,k) is None else F(c(F,k))[0],"_top",None if t is None else F(t)[0]); return t
W._top=spy; b=W._flat_probit(S); print("value",b[0],"eta",X@b[1]); print(W._flat(S,"probit"),"true",exact(g,n,s,l,f))
r=(np.bincount(g,n*f)/np.bincount(g,n*(s-l)))[g]; print("best value",float(np.sum(n*f*np.log(r))-np.sum(n*r*(s-l))))
