"""One failure among many running: how long does maximum_check() take?"""
import time,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from mine import *
for seed in (20461227,20461231):
  for i in range(10):
    x,e,c,n,Z=data(seed,i,"one failure")
    for k,f in (("W",sp.WeibullAH),("G",sp.AH(sp.Gompertz))):
        try: m=f.fit(x,Z=Z,c=c,tl=np.where(e>0,e,-np.inf))
        except Exception: continue
        t=time.time(); q=m.maximum_check(); t=time.time()-t
        if t>4: print(seed,i,k,m.maximum,q.status,round(t,1),q.why[:100])
