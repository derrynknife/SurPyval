"""Bootstrap bounds of a fit that did not run off, while some of its refits do."""
import numpy as np,warnings,surpyval as sp,collections
r=np.random.default_rng(9006); n=0
while n<3:
    u=r.gamma(.5,2,4000); u=u[r.random(4000)<np.exp(-2*u)][:12]; g=np.repeat(np.arange(12),2); x=1+r.exponential(1,24)/u[g]
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); m=sp.ExponentialFrailty.fit(x,groups=g,tl=1.)
    if m.params[0]>20 or m.params[1]<.05: continue
    n+=1
    for a in (dict(p="theta"),dict(p="failure_rate")):
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try: v=m.param_cb(a["p"],method="bootstrap",n_boot=60,random_state=4)
            except Exception as e: v=type(e).__name__+" "+str(e)[:200]
        print(np.round(m.params,4),m.maximum,a["p"],v,[(k[:260],c) for k,c in collections.Counter(str(w.message) for w in W).items()],flush=True)
