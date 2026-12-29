"""The ends and the speed of _path_proof._Curve: no angle beyond c is further from the limit's than the slack, and none turns faster."""
import numpy as np
from surpyval.degradation import _path_proof as P
from surpyval.degradation.path_models import *
bad=0; fast=0; n=0
for q in range(400):
    r=np.random.default_rng([291233,q]); m=int(r.integers(3,9)); x=np.sort(np.round(r.uniform(.2,10,m),2)); 
    if np.unique(x).size<3: continue
    y=np.abs(r.normal(3,2,m))+.1
    for M in (ExponentialPath,PowerPath,MichaelisMentenPath,OffsetExponentialPath):
        C=P._Curve(M,x,y)
        for sign,(c,angle,slack) in zip((-1,1),C.ends()):
            cs=c+sign*np.r_[0,r.exponential(5,20)]; a=C.angles(C.directions(cs)); n+=1; bad+=np.max(np.abs(a-angle))>slack+P._ULP*4
        c=r.normal(0,1,60); d=r.normal(0,.1,60); fast+=np.max(np.abs(C.angles(C.directions(c+d))-C.angles(C.directions(c)))-C.speed*np.abs(d))>1e-12
print(n,'ends, off by more than the slack',bad,', faster than the speed',fast)
