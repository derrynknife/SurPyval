import numpy as np, warnings; warnings.simplefilter("ignore")
from surpyval.recurrent._stage_proof import Configurations
rng=np.random.default_rng(20261227); n=bad=0; worst=-9e9; near=np.inf
import time; t0=time.time()
while time.time()-t0<40:
    K=int(rng.integers(2,7)); N=rng.integers(1,12,K); F=rng.binomial(N,rng.uniform(.1,.95,K)); 
    if rng.random()<.6: j=rng.integers(K); F[j]=N[j]
    of=Configurations(F,N)
    size=10.**rng.uniform(-9,.5,400); b=10.**rng.uniform(-1.5,1.2,400)
    # some corners just on the edge of a configuration with every trial failed
    logs=of.logs(b)[0]; logs[:,1:]+=np.log(b)[:,None]; i=int(rng.integers(K)); x=np.minimum(-logs[:,i],0.); x=np.where(rng.random(400)<.4,-10.**rng.uniform(-6,1,400),x)
    c=np.stack([x,b],1)[:,None]+size[:,None,None]*rng.normal(size=(400,3,2))*np.stack([np.ones(400),b],1)[:,None]
    if rng.random()<.5: c[:,0]=np.stack([x,b],1)
    c[...,1]=np.maximum(c[...,1],1e-6)
    top=of.ceilings(c)
    w=rng.dirichlet([.4]*3,(12,400)); w[0]=[1,0,0];w[1]=[0,1,0];w[2]=[0,0,1]
    for q in w:
        z=np.einsum('ij,ijk->ik',q,c); v=of.value(z); ok=(z[:,0]<=0)&np.isfinite(v)
        d=(v-top)[ok]; n+=ok.sum()
        if d.size:
            m=np.max(np.where(np.isnan(d),-np.inf,d)); 
            if m>worst: worst=m
            hit=d>1e-12
            if hit.any() and bad<5: k=np.flatnonzero(ok)[np.argmax(d)]; print("above its ceiling by",d.max(),"F",F,"N",N,"cell",c[k].tolist(),"top",top[k])
            bad+=int(hit.sum())
print("members",n,"above their ceiling",bad,"worst",worst)
