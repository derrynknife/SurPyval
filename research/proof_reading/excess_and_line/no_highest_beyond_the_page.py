import numpy as np,warnings,surpyval as sp
from surpyval.univariate.regression import *
import surpyval.univariate.regression as R
warnings.simplefilter("ignore")
r=np.random.default_rng(3); n=30; Z=(r.random(n)<.5)*1.; x=r.weibull(1.8,n)*10; Z=np.where(x<x.max(),Z,0)
for nm in ("GammaAH","WeibullAH"):
    m=getattr(R,nm).fit(x,np.abs(r.normal(size=n))[:,None]+.1); print(nm,m.maximum,m.maximum_exists)
m=AH(sp.Gompertz).fit(x,np.abs(r.normal(size=n))[:,None]+.1) if callable(AH) else None
print("Gompertz",m.maximum,m.maximum_exists)
xl=x.copy(); c=np.zeros(n); i=np.argsort(x)[:3]; c[i]=-1
m=R.WeibullAH.fit(x,np.abs(r.normal(size=n))[:,None]+.1,c=c); print("some found failed",m.maximum,m.maximum_exists)
