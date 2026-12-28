"""The Beta on (0, b): the peaks over b alone."""
import sys;sys.path.insert(0,sys.path[0])
from ends import *
import collections,time
def slope_b(x,b):
    r=surface(x,np.zeros_like(b),b);return r[0],r[2],r[3],r[4]
for sh in((3,4),(1.5,1.5),(.7,3),(2,8)):
    for n in(20,60,200):
        C=collections.Counter();t=time.perf_counter()
        for s in range(200):
            x=np.random.default_rng([8,n,s]).beta(*sh,n);b=x.max()+x.max()*np.geomspace(1e-6,1e5,400)
            L,g,al,be=slope_b(x,b);sg=np.sign(g);ch=np.flatnonzero(sg[1:]!=sg[:-1])
            C["peaks %d, low %d"%(sum(sg[i]>0 for i in ch),sum(sg[i]<0 for i in ch))]+=1
        print(sh,n,dict(C),"%.4fs"%((time.perf_counter()-t)/200),flush=True)
