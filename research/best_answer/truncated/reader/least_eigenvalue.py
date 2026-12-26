"""Can a true 0 read as more than 1e-14 of the trace?"""
import numpy as np
for p in (2,4,8,16):
    for N in (30,1000,100000,1000000):
        if p*N>9e6: continue
        out=[]
        for seed in range(30 if N<1e5 else 6):
            rng=np.random.default_rng([seed,p,N]); X=np.c_[np.ones(N),rng.normal(size=(N,p-1))]; X=np.c_[X,X[:,1:] @ np.round(rng.normal(size=p-1),1)] if seed%2 else np.c_[X,X[:,-1]*(1+0)]
            w=10**rng.uniform(-3,3,N); B=(X.T*w)@X; out.append(np.linalg.eigvalsh(B)[0]/np.trace(B))
        print(p+1,"numbers",N,"units: a true 0 reads at most %.1e of the trace, at least %.1e"%(max(out),min(out)))
