# beats_the_limit asked of members at offsets ever further below the data
import sys,time,numpy as np,surpyval as sp
from collections import Counter
from surpyval.univariate.parametric.fitters import offset_spacings as o, spacings_proof as s
np.seterr(all="ignore"); rng=np.random.default_rng(int(sys.argv[1])); C=Counter(); ex=[]; t0=time.time(); i=0
while time.time()-t0<45:
    i+=1; d=(sp.Weibull,sp.LogNormal,sp.LogLogistic)[i%3]; k=int(rng.integers(4,40)); 
    x=np.unique(np.round(20-rng.gumbel(0,3,k)*(1 if i%2 else -1),2)); n=np.where(rng.random(len(x))<.3,rng.integers(1,400,len(x)),1); n[0]=1
    r=s.spacings_of(x,np.zeros(len(x)),n); ov=o._Offsets(d,r); L=ov.best_at(1.,ov.start(1.))
    if L is None: continue
    q=ov.best_at(.999,L[2])
    if q is None: continue
    slope=(q[0]-L[0])/.001      # of the measure in 1-e, at the limit law
    for t in (1e-3,1e-6,1e-9,1e-11,1e-12,1e-13,1e-14):
        m=ov.best_at(1-t,L[2])
        if m is None: continue
        p=ov.params(1-t,m[2]); b=o.beats_the_limit(d,r,p); C[t,"falls" if slope<0 else "rises",b]+=1
        if b and slope<-1e-3: ex.append((slope*t,d.name,x.tolist()[:4],len(x),t,p.tolist(),L[1]-L[0]))
print(dict(sorted(C.items()))); print("false",len(ex)); [print(e) for e in sorted(ex)[:4]]
