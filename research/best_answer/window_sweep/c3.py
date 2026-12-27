from sweep import *
from s5h import *
A,B,Z=rows("R",n=40)
a,b=[sp.Turnbull.fit(**d) for d in(A,B)]
print("sf same",np.abs(a.sf(T)-b.sf(T)).max()); print("cb",a.cb(T).round(4).tolist(),b.cb(T).round(4).tolist(),sep="\n")
for k in sorted(vars(a)):
    try:
        p,q=np.asarray(getattr(a,k),float),np.asarray(getattr(b,k),float)
        if p.shape!=q.shape or not np.allclose(p,q,equal_nan=True,atol=1e-9): print("attr",k,p.ravel()[:12].round(4),q.ravel()[:12].round(4))
    except Exception as e: pass
for est in("Kaplan-Meier","Nelson-Aalen","Fleming-Harrington"):
    a,b=[sp.Turnbull.fit(**d,turnbull_estimator=est) for d in(A,B)]; print(est,np.nanmax(np.abs(a.cb(T)-b.cb(T))))
p,q=[sp.Weibull.fit(**d).get_plot_data(heuristic="Turnbull") for d in(A,B)]
for k in p:
    try:
        u,v=np.asarray(p[k],float),np.asarray(q[k],float)
        if u.shape!=v.shape or not np.allclose(u,v,equal_nan=True,rtol=1e-4): print("plot",k,u.shape,v.shape,u.ravel()[:6],v.ravel()[:6])
    except Exception: pass
