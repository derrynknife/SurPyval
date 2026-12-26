# the one-parameter least-squares ceiling, beside a search; and a window
import time,numpy as np,surpyval as sp
from surpyval.univariate.parametric.fitters import squares_proof as q
np.seterr(all="ignore"); rng=np.random.default_rng(4); t0=time.time(); n=b=0
while time.time()-t0<25:
    d=(sp.Exponential,sp.Rayleigh)[n%2]; k=int(rng.integers(1,8)); x=np.sort(np.round(np.exp(rng.normal(0,rng.choice([.1,1,3]),k)),3)); p=np.sort(rng.random(k)**rng.choice([.3,1,4]))
    g=np.exp(np.linspace(-14,14,4001)); T=((d.ff(x[None],g[:,None]) if True else 0)-p)**2; best=T.sum(1); th=g[np.argmin(best)]*np.exp(rng.normal()*rng.choice([0,.01,1]))
    c=q.least_squares_ceiling(d,x,p,[th]); own=float(((d.ff(x,th)-p)**2).sum()); n+=1
    if c is None or c.short_by is None: continue
    if best.min()<own-c.short_by-1e-10: b+=1
print("one parameter",n,"below the bound",b)
