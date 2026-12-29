"""Do the planes of Theorem A14 touch at points outside the support?"""
import numpy as np, warnings; warnings.simplefilter('ignore'); import surpyval as sp
from surpyval.univariate.regression.additive_hazards import _proof as P, _linear_region as R
out=tot=fits=0; ex=None
orig=P.ceiling_over
for q in range(150):
    r=np.random.default_rng([291229,q]); N=int(r.integers(6,20)); x=np.round(r.exponential(5,N)+.1,2); Z=r.integers(0,3,(N,1)).astype(float); c=(r.uniform(size=N)<.4).astype(int); c[0]=0
    if Z.min()==Z.max(): continue
    try: M=sp.AH(sp.Exponential).fit(x,Z,c=c)
    except Exception: continue
    reg=R.region_of_fit(M.model,M.data,M.params,list(range(len(M.params))))
    if reg is None: continue
    pts=[]; cls=type(reg); f=cls.log_likelihood
    def g(self,v,*a,**k):
        o=f(self,v,*a,**k); pts.append((np.array(v),o[0])); return o
    cls.log_likelihood=g
    try: found=orig(reg)
    finally: cls.log_likelihood=f
    if found is None or not found.near: continue
    fits+=1; rows,off=reg.limits; last=pts[-2:]  # the planes that were used
    bad=[v for v,val in last if np.isfinite(val) and np.min(rows@v+off)<0]
    if bad: out+=1; ex=ex or (q,found,np.min(rows@bad[0]+off),bad[0])
print(fits,'proven fits,',out,'with a used point outside the support; e.g.',ex)
