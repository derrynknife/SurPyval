# at the head: the slope at t = 0 against a one-sided difference, concavity along t >= 0, and the stated "falls" flag against the exact best (a, b)
import sys,time,numpy as np, surpyval as sp
from surpyval.univariate.parametric.fitters import offset_spacings as o, spacings_proof as s
np.seterr(all="ignore"); rng=np.random.default_rng(int(sys.argv[1])); t0=time.time(); n=bad=conc=flag=close=0; near=np.inf
while time.time()-t0<45:
    d=(sp.Weibull,sp.LogNormal,sp.LogLogistic)[n%3]; k=int(rng.integers(4,12)); x=np.sort(np.round(rng.normal(20,4,k),2))
    if len(set(x))<k: continue
    w=np.where(rng.random(k)<.4,rng.integers(1,60,k),1); w[0]=1; c=np.where(rng.random(k)<.2,rng.choice([-1,1],k),0); c[0]=0
    r=s.spacings_of(x,c,w)
    if o._no_answer(r) is not None: continue
    ov=o._Offsets(d,r); e=float(rng.choice([1,1,.8,.4,.1])); f=e*float(rng.choice([.5,.8,.95])); b=ov.best_at(e,ov.start(e))
    if b is None: continue
    n+=1; P=ov.piece(e,f); v=np.r_[b[2],0.]; F=lambda q:ov.above(P,q)
    g=F(v)[1][2]; h=1e-5*v[1]; F0,F1,F2=(F(v+np.array([0,0,j*h]))[0] for j in(0,1,2)); right=(4*F1-F2-3*F0)/(2*h)
    if abs(right-g)>1e-3*(1+abs(g))+1e-9*abs(F0)/h: bad+=1
    p,q=(np.array([v[0]+rng.normal(),v[1]*np.exp(rng.normal()*.5),0])+np.array([0,0,1])*v[1]*rng.random() for _ in(0,1))
    if np.all(P.slope@p>0) and np.all(P.slope@q>0):
        a1,a2,m=F(p)[0],F(q)[0],F((p+q)/2)[0]
        if np.isfinite([a1,a2,m]).all() and m<(a1+a2)/2-1e-9*(1+abs(m)): conc+=1
    ce=ov.ceiling(e,f,b,ov.best_at(f,b[2]))
    if ce and ce[1]:
        flag+=1; near=min(near,-g); inner=max(((ov.best_at(e+(f-e)*u,b[2]) or (-np.inf,))[0] for u in(.003,.03,.2,.6)))
        close+=inner>b[1]+1e-10
print(sys.argv[1],"pieces",n,"slope wrong",bad,"not concave",conc,"flag falls",flag,"flag wrong",close,"least fall flagged",near)
