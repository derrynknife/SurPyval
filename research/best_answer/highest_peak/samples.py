"""Random samples, by number: ordinary (3-40 units), odd (3-8 rows of every kind), small (2-5 rows)."""
import numpy as np
inf=np.inf; FAM=["Weibull","LogNormal","LogLogistic","Normal","Logistic","Gumbel","GumbelLEV"]
def ordinary(k):
    """3-40 units on test or in a fleet: late entry, retirement, inspections."""
    rng=np.random.default_rng([2025,1,k]); n=int(rng.integers(3,41)); T=100*rng.weibull(rng.choice([.8,1.5,3.]),n*60)+1e-3; how=int(rng.integers(4))
    E=rng.uniform(0,80,n*60) if how in(0,2) else np.full(n*60,-inf); R=rng.uniform(60,250,n*60) if how in(1,2) else np.full(n*60,inf)
    if how==3: s=rng.random(n*60)<.5; E=np.where(s,rng.uniform(0,80,n*60),-inf); R=np.where(~s&(rng.random(n*60)<.5),rng.uniform(60,250,n*60),inf)
    keep=(T>E)&(T<R); T,E,R=T[keep][:n],E[keep][:n],R[keep][:n]; n=len(T); c=np.zeros(n,int); lo,hi=T.copy(),T.copy()
    C=rng.uniform(40,200,n); cens=(C<T)&(C>E)&np.isinf(R)&(rng.random(n)<.7); c[cens]=1; lo[cens]=hi[cens]=C[cens]
    ins=(~cens)&(rng.random(n)<rng.choice([0,.3])); g=np.floor(T/20)*20; g2=g+20; lo=np.where(ins,np.maximum(g,np.where(np.isinf(E),0,E)),lo); hi=np.where(ins,np.minimum(g2,R),hi); c[ins]=2
    b=ins&(lo<=0); c[b]=-1; lo[b]=hi[b]
    return FAM[k%7],dict(x=np.round(np.stack([lo,hi],1),3),c=c,n=np.ones(n,int),tl=np.round(E,3),tr=np.round(R,3))
AG=np.array([1.,2.,3.,4.,5.,6.,7.,9.])
def odd(k):
    """3-8 rows of every kind, on a few ages."""
    rng=np.random.default_rng([2025,2,k]); m=int(rng.integers(3,9)); rows=[]
    while len(rows)<m:
        l=rng.choice([-inf,-inf,0.,1.,2.,3.,4.]); r=rng.choice([inf,inf,3.,5.,6.,7.,9.])
        if not l<r: continue
        c=int(rng.integers(4)); ag=AG[(AG>l)&(AG<r)]
        if not len(ag): continue
        x=rng.choice(ag); y=x
        if c==3:
            c=2; e=np.unique(np.concatenate([ag,[max(l,0.)],[r] if np.isfinite(r) else []]))
            if len(e)<2: continue
            x,y=np.sort(rng.choice(e,2,replace=False))
        else: c=[0,1,-1][c]
        rows.append((x,y,c,int(rng.integers(1,4)),l,r))
    a=np.array(rows); return FAM[k%7],dict(x=a[:,:2],c=a[:,2].astype(int),n=a[:,3].astype(int),tl=a[:,4],tr=a[:,5])
def small(k):
    """2-5 rows, more of them alike."""
    rng=np.random.default_rng([2025,3,k]); m=int(rng.integers(2,6)); rows=[]
    ag0=np.array([1.,2.,3.,5.,8.])
    while len(rows)<m:
        l=rng.choice([-inf,0.,1.,2.,4.]); r=rng.choice([inf,3.,4.,5.,7.,9.])
        if not l<r: continue
        c=int(rng.integers(4)); ag=ag0[(ag0>l)&(ag0<r)]
        if not len(ag): continue
        x=rng.choice(ag); y=x
        if c==3:
            c=2; e=np.unique(np.concatenate([ag,[max(l,0.)],[r] if np.isfinite(r) else []]))
            if len(e)<2: continue
            x,y=np.sort(rng.choice(e,2,replace=False))
        else: c=[0,1,-1][c]
        rows.append((x,y,c,int(rng.integers(1,4)),l,r))
    a=np.array(rows); return FAM[k%7],dict(x=a[:,:2],c=a[:,2].astype(int),n=a[:,3].astype(int),tl=a[:,4],tr=a[:,5])
