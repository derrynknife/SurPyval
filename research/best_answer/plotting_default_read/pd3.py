import warnings; warnings.simplefilter("ignore")
import numpy as np,surpyval as sp
from surpyval.diagnostics.univariate import bootstrap
x=np.round(np.random.default_rng(5).weibull(1.7,30)*4+1); c=(np.arange(30)%4==0).astype(int)
for tag,k in(("ties",dict(x=x)),("ties censored",dict(x=x,c=c)),("late",dict(x=x+1,tl=np.full(30,1.)))):
    for h in(None,"Nelson-Aalen","Fleming-Harrington","Median"):
        try:
            m=sp.Weibull.fit(how="MPP",**k,**({"heuristic":h} if h else {})); b=bootstrap(m,40,random_state=1); print(tag,h,m.params.round(6),{a:round(v,4) for a,v in b["p"].items()},b["draws"].sum().round(9))
        except Exception as e: print(tag,h,repr(e)[:140])
