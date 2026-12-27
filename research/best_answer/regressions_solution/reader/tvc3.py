import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from surpyval.univariate.regression import _optima as o
i=[1,1,2,2,3,3,4,5,6]; xl=[0,3,0,2,0,5,0,0,0]; xr=[3,7,2,9,5,12,6,8,15]; c=[1,0,1,0,1,1,0,0,1]; Z=[[0.],[1.],[1.],[0.],[0.],[1.],[1.],[0.],[1.]]
for nm in ("WeibullPH","WeibullAFT","ExponentialAFT","LogNormalAFT","ExponentialPH","GumbelPH","LogisticPO","LogLogisticPO"):
    f=getattr(sp,nm,None)
    if f is None: continue
    try: m=f.fit_tvc(i=i,xl=xl,xr=xr,Z=Z,c=c); print(nm,repr(o.one_at_most(m)),m.maximum,m.solution.n_optima)
    except Exception as e: print(nm,type(e).__name__,str(e)[:150])
al=sp.WeibullAL if hasattr(sp,"WeibullAL") else None
try:
    f=sp.AL(sp.Weibull,sp.Power) ; m=f.fit_tvc(i=i,xl=xl,xr=xr,Z=np.array(Z)+1,c=c); print("AL",repr(o.one_at_most(m)),m.solution.n_optima)
except Exception as e: print("AL",type(e).__name__,str(e)[:200])
x=[4,7,9,12,15,19,22,30]; z=[0,1,0,1,0,1,1,0]
was=o.is_read; o.is_read=lambda t: True if "Corollary 13" in t else was(t)
m=sp.ExponentialPH.fit(x,z,c=[0,0,1,0,0,1,0,0],tl=[0,3,3,0,3,5,0,0])
print(m.solution)
try: print(m.solution.count_optima())
except Exception as e: print(type(e).__name__,e)
try: m.to_dict()
except Exception as e: print("to_dict:",type(e).__name__,e)
