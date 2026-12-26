import numpy as np
def make(rng,late,K,q):
    N=int(rng.integers(4,11)); hi=int(rng.choice([4,8,30])); c=rng.choice([-1,0,1,2],N,p=rng.choice([0,1,2])*0+[.15,.35,.25,.25] if rng.random()<.7 else [.05,.05,.3,.6])
    xl=rng.integers(1,hi,N).astype(float); xr=np.where(c==2,xl+rng.integers(1,max(2,hi//2),N),xl)
    tl=np.where(rng.random(N)<.5,np.maximum(0,xl-rng.integers(1,hi,N)),0.) if late else np.zeros(N)
    if late: tl=np.where(c==-1,np.minimum(tl,xl-1),tl)
    Z=rng.integers(0,3,(N,q)).astype(float) if rng.random()<.5 else np.round(rng.normal(size=(N,q)),1)
    n=np.where(rng.random(N)<.2,rng.choice([2,7,300],N),1)
    e=np.where(c==1,-1,rng.integers(0,K,N))
    return xl,xr,c,tl,Z,n,e
