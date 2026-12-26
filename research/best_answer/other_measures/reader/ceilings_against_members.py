# does a piece's ceiling lie below a member inside the piece?
import sys,numpy as np, surpyval as sp
from surpyval.univariate.parametric.fitters import offset_spacings as o, spacings_proof as spp
np.seterr(all="ignore")
seed=int(sys.argv[1]); rng=np.random.default_rng(seed)
import time
t0=time.time()
tot=bad=atend=0; worst=[]
for k in range(100000):
    if time.time()-t0>45: break
    d=(sp.Weibull,sp.LogNormal,sp.LogLogistic)[k%3]
    n=int(rng.integers(5,12)); x=np.sort(np.round(rng.weibull(rng.choice([.8,1.5,3,8]),n)*10+3,2))
    w=np.where(rng.random(n)<.5,rng.integers(1,80,n),1); w[0]=1; cc=np.where(rng.random(n)<.25,rng.choice([-1,1],n),0); cc[0]=0; r=spp.spacings_of(x,cc,w)
    if o._no_answer(r) is not None: continue
    ov=o._Offsets(d,r)
    e=float(rng.choice([1.,.8,.6,.4,.1])); f=e*float(rng.choice([.25,.5,.75,.9]))
    b=ov.best_at(e,ov.start(e)); 
    if b is None: continue
    bf=ov.best_at(f,b[2])
    c=ov.ceiling(e,f,b,bf)
    if c is None: continue
    tot+=1
    inner=[(ov.best_at(g,b[2]),g) for g in np.linspace(e,f,9)[1:]]
    m=max(((q[0],g) for q,g in inner if q is not None),default=(-np.inf,0))
    if m[0]>c[0]+1e-9: 
        bad+=1; worst.append((m[0]-c[0],d.name,e,f,x.tolist(),c,m))
        atend+=bool(c[1])
print(seed,"ceilings",tot,"below a member",bad,"of them at_end",atend)
worst.sort(key=lambda t:-t[0])
for w in worst[:3]: print(w)
