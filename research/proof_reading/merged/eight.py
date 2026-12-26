import warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
for n in ("Weibull","GeneralizedGamma","ExpoWeibull"):
  for k in (dict(x=[5.,5],c=[-1,1]),dict(x=[5.]*5,c=[-1,-1,-1,1,1])):
    try: m=getattr(sp,n).fit(**k); print(n,k["c"],m.maximum,m.params,-float(m.neg_ll()))
    except Exception as e: print(n,k["c"],type(e).__name__,str(e)[:330])
