import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from surpyval.univariate.regression import _fit_skeleton as F
x=np.array([9.6,3.9,4.8,8.8,4.3]); tr=np.array([10,4,5,9,9.]); Z=np.array([2,0,0,3,1.]); n=[1,3,1,1,1]
if hasattr(F,"_back_from_a_limit"):
    o=F._back_from_a_limit
    def b(v,ways,start,arr):
        print("   asked:",v.maximum,v.no_maximum,v.reason,v.res.fun)
        if v.no_maximum or v.maximum=="local maximum":
            for w in ways():
                r=arr(start(w)); print("     way",w,None if r is None else (r.maximum,r.res.fun,r.res.x))
        return o(v,ways,start,arr)
    F._back_from_a_limit=b
for u in(1000,1,.5,.1,.05,.02,.01,.003,.001,1e-4,1e-6):
    m=sp.WeibullPH.fit(x*u,Z=Z,tr=tr*u,n=n); print(u,-m.neg_ll()+7*np.log(u),m.maximum,m.params,flush=True)
