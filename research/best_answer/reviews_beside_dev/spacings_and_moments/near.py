import surpyval as sp,numpy as np,warnings; warnings.simplefilter("ignore")
def g(D,x,h):
    try: m=D.fit(x,how=h); return f"{m.optimizer}/{m.maximum}/{m.maximum_check().status} {[float('%.4g'%v) for v in m.params]}"
    except Exception as e: return type(e).__name__+" "+str(e)[:60]
b=np.array([0.,1,3,7])
for D in(sp.Weibull,sp.LogLogistic,sp.LogNormal,sp.Normal):
    for h in("MPS","MOM"):
        print("==",D.name,h)
        for e in(1e-3,1e-6,1e-9,1e-12,1e-14,1e-15): print("  apart",e,g(D,5*(1+e*b),h))
        for u in(1e-300,1e-200,1e-160,1e-100,1e100,1e150,1e160,1e200,1e300): print("  unit",u,g(D,np.array([3.,5,8,13])*u,h))
