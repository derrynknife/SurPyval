"""Buckley-James fits, for two versions."""
import numpy as np,surpyval as sp,warnings
for s in range(400):
    r=np.random.default_rng([9811,s]); n=[8,15,40][s%3]; Z=r.normal(size=(n,1+s%2)); x=np.round(np.exp(Z[:,0]*.5+r.normal(size=n)),1)+.1; c=(r.random(n)<[.2,.5,.7][s%3])*1; c[0]=0
    kw={} if s%5 else dict(n=r.integers(1,4,n))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=sp.BuckleyJames.fit(x,Z,c=c,**kw); o=(np.round(np.ravel(m.beta if hasattr(m,"beta") else m.params),11).tolist(),m.converged,m.n_iter if hasattr(m,"n_iter") else 0)
        except Exception as e: o=(type(e).__name__,str(e)[:100])
    print(s,o,[str(q.message)[:150] for q in w])
