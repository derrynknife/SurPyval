# is above() concave across t=0, and is its slope at t=0 the slope into the piece?
import numpy as np, surpyval as sp
from surpyval.univariate.parametric.fitters import offset_spacings as o, spacings_proof as spp
np.seterr(all="ignore")
rng=np.random.default_rng(20261226)
stat={}
ex=[]
for k in range(400):
    d=(sp.Weibull,sp.LogNormal,sp.LogLogistic)[k%3]
    n=rng.integers(4,12); x=np.sort(np.round(rng.weibull(rng.choice([.8,1.5,3,8]),n)*10+3,2))
    r=spp.spacings_of(x,np.zeros(n),np.ones(n))
    if o._no_answer(r) is not None: continue
    ov=o._Offsets(d,r)
    e=float(rng.choice([1.,.8,.4,.1])); f=e*float(rng.choice([.5,.9,.99]))
    b=ov.best_at(e,ov.start(e))
    if b is None: continue
    P=ov.piece(e,f); v=np.r_[b[2],0.]
    g=ov.above(P,v)[1][2]; h=1e-6*b[2][1]
    F=lambda t: ov.above(P,np.r_[b[2],t])[0]
    right=(F(h)-F(0))/h; left=(F(0)-F(-h))/h
    tol=1e-6*(1+abs(g))
    rec=stat.setdefault((d.name,e),[0,0,0,0]); rec[0]+=1
    if right-left>10*tol: rec[1]+=1
    if right-g>10*tol: rec[2]+=1
    if g<-1e-7 and right>0:
        rec[3]+=1; ex.append((d.name,e,f,x.tolist(),g,right,left,ov.ceiling(e,f,b,None)))
for a,b in stat.items(): print(a,"n,convex kink,slope understated,sign wrong",b)
for q in ex[:6]: print(q)
