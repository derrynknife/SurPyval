"""Neither case of Theorem 2(b): a unit without a late entry, last seen running before x_1, and all others entered late."""
import numpy as np
x=np.array([5.,7,9,14,20]); l=np.array([2.,3,4,3,2]); q=1.   # q: running, seen from the start, last seen at 1
L=lambda g,b: 5*np.log(b)-b*np.sum(x-np.maximum(l,g))-b*max(q-g,0)
r=np.random.default_rng([2,2406])
for g in (0,.5,1.5,1.9,5):
    b=5/(np.sum(x-np.maximum(l,g))+max(q-g,0)); near=max(L(min(u,5),v) for u,v in zip(g+r.uniform(-.05,.05,20000),b+r.uniform(-.02,.02,20000)))-L(g,b); print("offset",g,"best",round(L(g,b),5),"most gained within a short way",near)
x=np.array([5.,7,9,14,20]); l=np.array([1.,2,3,2,1]); L=lambda g,b: 5*np.log(b)-b*np.sum(x-np.maximum(l,g)); b=5/np.sum(x-l); print("at the first entry itself, a little later:",L(1.01,b)-L(1.,b))
