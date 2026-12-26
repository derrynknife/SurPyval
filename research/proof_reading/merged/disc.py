import warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from scipy.optimize import minimize
x=np.array([1,2,2,3,4,4,5,6,8,11.])
for nm in ("InverseGaussian","Gompertz"):
    L=getattr(sp,nm); m=sp.Discretize(L).fit(x); i=L.fit(np.c_[x-1,x],c=np.full(10,2)) 
    f=lambda q:-np.sum(np.log(np.maximum(L.ff(x,q[0] if nm=="Gompertz" else np.exp(q[0]),np.exp(q[1]))-L.ff(x-1,q[0] if nm=="Gompertz" else np.exp(q[0]),np.exp(q[1])),1e-300)))
    b=min((minimize(f,[a,c],method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-11,maxiter=2000)) for a in ((-.5,-.1,.01,.1,.3,1) if nm=="Gompertz" else (-1,0,1,2,3)) for c in (-4,-2,0,2)),key=lambda o:o.fun)
    print(nm,"counts",m.maximum,m.maximum_gap,m.params,float(m.neg_ll()),"| intervals",i.maximum,i.maximum_gap,i.params,float(i.neg_ll()),"| mine",b.fun)
    try: q=m.maximum_check(); print("  ",q.status,q.theorem,q.why[:140])
    except Exception as e: print(e)
