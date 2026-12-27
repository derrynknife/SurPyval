"""Gauge fits with a stress on coarse readings, some of which do not move at
one stress, and fine gauges with shapes above the start's cap: one line each.
Seeds 0..59 and 0..11 fixed before any run."""
import json,sys,time,warnings,numpy as np
from surpyval.degradation import GammaProcess
warnings.simplefilter("ignore"); k=int(sys.argv[1])
def go(tag,*a,**kw):
    t=time.time()
    try: m=GammaProcess.fit(*a,**kw); r=[float(m.alpha),float(m.beta),None if m.gamma is None else np.ravel(m.gamma).tolist(),float(m.neg_ll()),m.maximum]
    except Exception as e: r=[None,None,None,None,type(e).__name__+": "+str(e)[:110]]
    print(json.dumps([tag,*r,round(time.time()-t,1)]),flush=True)
for s in range(60):
    if s%4!=k: continue
    r=np.random.default_rng([700,s]); u=4; m=int(r.integers(3,8)); z=np.repeat([0.,1.],2); sh=r.uniform(.3,8)
    mean=np.where(z==0,r.choice([.05,1.,2.]),2.); dy=r.gamma(sh,mean[:,None]/sh,(u,m)); 
    if s%3==0: dy=np.where(z[:,None]==0,r.choice([0.,2.],(u,m)),2.)
    y=2*np.floor(np.column_stack([np.zeros(u),dy.cumsum(1)])/2+1e-9); x=np.tile(np.arange(m+1.),u); i=np.repeat(np.arange(u),m+1)
    if not (np.diff(y,axis=1)>0).any(): continue
    go(f"Z {s}",x,y.ravel(),i,100.,Z=np.repeat(z,m+1),y0=0.,gauge=2.,rounding="floor")
for s in range(12):
    if s%4!=k: continue
    r=np.random.default_rng([701,s]); sh=[1.5e3,4e3,1.2e4][s%3]; dy=r.gamma(sh,1/sh,(3,8)); g=[1e-3,2e-2][s//3%2]
    y=g*np.round(np.column_stack([np.zeros(3),dy.cumsum(1)])/g); go(f"F {s} shape {sh:g} gauge {g}",np.tile(np.arange(9.),3),y.ravel(),np.repeat(np.arange(3),9),100.,y0=0.,gauge=g)
