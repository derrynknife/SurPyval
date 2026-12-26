import warnings,numpy as np
from surpyval import *; from surpyval.degradation import DestructiveDegradation as D
t=np.repeat([1.,4.,9.,16.],3)
for law in(Normal,LogNormal,Gumbel,Weibull):
  for nm,y in(("line",60-2*t),("sqrt",60-10*np.sqrt(t))):
    for tr in("best","linear" if nm=="line" else "sqrt"):
        yy=np.log(y) if False else y
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:m=D.fit(t,yy,threshold=10.,distribution=law,transform=tr);print(law.name,nm,tr,"->",m.transform,m.maximum,"sigma %.4g"%m.sigma,"mean life",np.round(m.mean() if hasattr(m,"mean") else np.nan,3),"warned" if any("maximum" in str(x.message) for x in w) else "silent")
            except Exception as e:print(law.name,nm,tr,"->",type(e).__name__)
