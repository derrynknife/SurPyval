import surpyval as sp,numpy as np,warnings
r=np.random.default_rng(4)
for h in ("MPS","MOM"):
  for c in (None,(r.random(40)<.2).astype(int)):
    x=10*np.random.default_rng(3).weibull(1.5,40)+.1
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            b=sp.fit_best(x,c=c,how=h); print(h,c is None,type(b).__name__,b.dist.name if hasattr(b,"dist") else "",np.round(b.params,3) if hasattr(b,"params") else "",[str(q.message)[:110] for q in w][:4])
        except Exception as e: print(h,type(e).__name__,str(e)[:200])
