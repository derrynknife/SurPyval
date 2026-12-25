"""Random triangles of the main region and points in them against their ceilings, and the floating-point likelihood against 80 digits."""
import sys; sys.path.insert(0,sys.path[0])
import numpy as np,time
from ceiling import *; from samples import *
rng=np.random.default_rng(5); worst=0; up=-inf; t0=time.time(); k=0; N=0
while time.time()-t0<50:
    k+=1; name,data=(odd if k%2 else ordinary)(k); P=problem(name,**data)
    if P is None: continue
    Z=15. if P.law!="normal" else 30.; a=np.exp(rng.uniform(np.log(1e-3),np.log(60),4)); b=rng.uniform(-Z-a,Z)
    v=P.L(a,b); e=np.array([L_mp(P,x,y) for x,y in zip(a,b)]); ok=np.isfinite(e)&(e>-1e4); worst=max(worst,np.max(np.abs(v-e)[ok],initial=0))
    # random triangles, random points in them
    M=400; c=np.stack([np.exp(rng.uniform(np.log(1e-2),np.log(60),M)),np.zeros(M)],1); c[:,1]=rng.uniform(-Z-c[:,0],Z); sz=np.exp(rng.uniform(-4,2,(M,1,1))); t=c[:,None,:]+sz*rng.normal(size=(M,3,2)); t=t[(t[...,0]>0).all(1)]
    A,B=t[...,0],t[...,1]; ca,cb=A.mean(1),B.mean(1)
    U=ceilings(P,t)[0]
    w=rng.dirichlet([1,1,1],(len(t),8)); X=np.einsum("mij,mjk->mik",w,t); V=P.L(X[...,0],X[...,1]); g=V-U[:,None]; g=np.where(np.isfinite(g),g,-inf); N+=g.size
    for i in np.argsort(-g.ravel())[:3]:
        i,j=np.unravel_index(i,g.shape)
        if g[i,j]>-1e-9 or i%50==0:
            h=L_mp(P,X[i,j,0],X[i,j,1])-U[i]
            if h>1e-9: print("ABOVE",k,P.law,t[i].tolist(),h)
            up=max(up,h)
print(k,"problems; likelihood against 80 digits: worst %.2g; %d points in triangles, highest above its ceiling %.2g"%(worst,N,up))
