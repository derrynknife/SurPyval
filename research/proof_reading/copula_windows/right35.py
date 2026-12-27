import numpy as np,surpyval as sp,warnings; from surpyval.multivariate import Clayton
W=sp.Weibull.from_params([1.,1.]); inf=np.inf
X=np.array([[1.,3.],[.8,.85],[.5,.9],[1.4,1.1]]); c=np.zeros((4,2),int); c[0,1]=1; t=np.full((4,2,2),[-inf,inf]); t[0,:,1]=[2.,3.2]
xl,xr=X.copy(),X.copy(); xr[0,1]=3.2; c2=c.copy(); c2[0,1]=2
for nm,kw in (("right-censored, right end 3.2",dict(c=c)),("window up to that end",dict(c=c2,xl=xl,xr=xr))):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=Clayton.fit(X,t=t,margins=[W,W],**kw); print(nm,np.round(m.params,4),round(float(m.neg_ll()),5),getattr(m,"maximum",None),"warnings",len(w))
        except Exception as e: print(nm,type(e).__name__,str(e)[:160])
