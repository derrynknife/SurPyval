import sys,numpy as np; sys.argv=["x"]; exec(open("../wt/exopt.py").read().split("part=0")[0])
import surpyval.univariate.regression._fit_skeleton as F_
r=np.random.default_rng([1,99]); n=40; Z=r.integers(0,3,(n,3)).astype(float); x=np.round(r.exponential(4,n),1)+.1; c=r.choice([-1,0,0,1],n); tl=np.where(c==-1,0,np.round(x*.4*r.random(n),2)); w=r.uniform(.3,3,n)
B=dict(x=x,Z=Z,c=c)
for nm,F in (("ExpPH",sp.ExponentialPH),("RayAFT",sp.AFT(sp.Rayleigh))):
    go(nm+" chk no windows",F,B); go(nm+" chk late",F,dict(B,tl=tl)); go(nm+" counts",F,dict(B,tl=tl,n=r.integers(1,5,n))); go(nm+" weights",F,dict(B,tl=tl),weights=w)
    go(nm+" ties/aliased",F,dict(B,tl=tl,Z=np.c_[Z[:,0],Z[:,0]*2,Z[:,1]])); go(nm+" fixed",F,dict(B,tl=tl),fixed={"coef_1":.4}); go(nm+" init",F,dict(B,tl=tl),init=[9.,1,1,1]); go(nm+" center",F,dict(B,tl=tl),center=True)
    for p in (.1,1.): go(nm+f" chk penalty {p}",F,dict(B,tl=tl),penalizer=p); go(nm+f" lasso {p}",F,dict(B,tl=tl),penalizer=p,l1_ratio=1.)
