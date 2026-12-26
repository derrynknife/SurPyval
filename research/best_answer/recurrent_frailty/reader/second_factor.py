# the 40 in place of the second factor: how far the best log A of a cluster, and the variance, move over the stretches that a cover uses
import sys,time,numpy as np,collections
from surpyval.utils import frailty_proof as f
np.seterr(all="ignore"); rng=np.random.default_rng([8,int(sys.argv[1])]); t0=time.time(); gap=collections.defaultdict(float); cnt=collections.Counter(); L=collections.defaultdict(float); big=collections.Counter()
old=f._cover
def lstar(F,m,t):    # argmax over l of psi+ml, by Newton in l
    l=np.log(np.maximum(m,1e-300)); 
    for _ in range(100):
        A=np.exp(l)[None]; u,s=F.moments(A,np.array([[t]])); g=m-A[0]*u[0]; H=A[0]*u[0]-A[0]**2*s[0]; st=np.clip(g/np.maximum(H,1e-12),-2,2); l=l+st
        if np.all(np.abs(st)<1e-9): break
    return l
def cover(F,taken,knots,theta,start,target):
    seen=[]; a0=F.above
    def above(c,at): seen.append((c,at)); return a0(c,at)
    F.above=above; v=old(F,taken,knots,theta,start,target); del F.above; k=type(F).__name__; cnt[k,v.gap is not None]+=1
    if v.gap is not None:
        for c,at in seen:
            d=np.max(np.abs(at-c.theta[:,None])); gap[k]=max(gap[k],d); big[k]+=int(np.sum(np.max(np.abs(at-c.theta[:,None]),axis=1)>40))
        for c,at in seen[-2:]:
            r=int(rng.integers(len(at))); m=c.mixed[r][-F.h.G:]
            if c.theta[r]>0:
                x=np.abs(lstar(F,m,at[r,-1])-lstar(F,m,c.theta[r])).max()
                if np.isfinite(x): L[k]=max(L[k],x)
    return v
f._cover=cover
while time.time()-t0<50:
    G=int(rng.integers(2,25)); m=rng.poisson(float(rng.choice([1,5,30]))*np.exp(rng.normal(size=G)*rng.choice([.3,1,2.5]))).astype(float); m[0]+=2; T=rng.uniform(.5,1,G); v=np.concatenate([np.log(t*rng.random(int(k))) for t,k in zip(T,m)])
    h=f.Histories(np.array([m.sum(),v.sum()]),m,f.Windows(np.full(G,-np.inf),np.log(T),np.column_stack([np.ones(G),np.zeros(G)]),np.ones(G,int),np.arange(G))); F=[f.Gamma,f.LogNormal,f.InverseGaussian][rng.integers(3)](h)
    phi,t=np.array([0.,1.]),1.
    for _ in range(4):
        r=f.prove(F,phi,t)
        if r.better is None: break
        phi,t=r.better
print("covers",dict(cnt),"| widest stretch of variance",dict(gap),"wider than 40:",dict(big),"| furthest log A",dict(L))
