"""3.3: is anything beyond the far shapes as likely as the number asked for?
Usage: check_far.py SEED (notes.md: 3 and 4)."""
import sys
import numpy as np
from surpyval.univariate.regression.distributional import _one_shape as o
np.seterr(all='ignore'); rng=np.random.default_rng(int(sys.argv[1])); bad=tot=0
for k in range(400):
    L=1+k%3; m=rng.integers(6,16); y=np.round(rng.normal(size=m)*rng.choice([.2,1]),4); f=rng.random(m)<.7; l=rng.integers(0,L,m)
    if len(set(l[f]))<L or len(set(l))<L: continue
    mix=k%2==0; X=np.eye(L)[l] if L>1 or mix else np.c_[np.ones(m),rng.normal(size=m).round(2)]
    p=o.Problem(y,rng.uniform(.3,3,m),f,X,l,mix); h=o._highest(p)
    if h is None: continue
    tt=h[1]-rng.choice([0,1,5]); r=p.far(tt)
    if r is None: continue
    tot+=1
    v=p.at_shapes(np.r_[r[1]*np.geomspace(1,10,25),r[0]/np.geomspace(1,10,10)]).value

    if np.nanmax(v)>tt: bad+=1
print('seed',sys.argv[1],'far bounds',tot,'broken',bad)
