# a bound does not depend on the unit of the covariate: Z in units of 1, 1e4, 1e-4, 100. seeds first
import sys,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); print(sp.__file__)
from surpyval.univariate.regression._likelihood_ratio import lr_search
N=int(sys.argv[1]); C={}
def one(x,Z,c,lat,k,al):
    m=sp.PromotionTimeCure(getattr(sp,lat)).fit(x,Z=Z*k,c=c); out={}
    for nm,sc in((m.parameter_names[1],1.),("theta_coef_0",k)):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); v=np.ravel(m.param_cb(nm,alpha_ci=al,method="lr"))*sc
        out[nm]=v
    return m,out
for s in range(-1,N):
    r=np.random.default_rng([128,s+1]); lat=("LogLogistic","Weibull")[s%2]; n=14
    if s<0: x=np.array([1.,2,2.5,3,3.5,4,4.5,5,6,7,8,9]); Z=np.array([[0.],[1.]]*6); c=np.zeros(12,int); lat="LogLogistic"
    else: x=10*r.weibull(1.6,n); Z=r.normal(size=(n,1)); c=(x>18).astype(int); x=np.minimum(x,18)
    al=[.05,.2,.01][s%3]; ref=None
    for k in(1.,100.,1e4,1e-4):
        try: m,o=one(x,Z,c,lat,k,al)
        except Exception as e: print(s,lat,k,type(e).__name__); break
        th=m.params[list(m.parameter_names).index("theta")]
        if th<30: break
        if ref is None: ref=o
        for nm in o:
            d=np.array_equal(o[nm],ref[nm]) or np.allclose(o[nm],ref[nm],rtol=1e-4,atol=0)
            kk=(k,"agree" if d else "open where unit 1 is closed" if (np.isinf(o[nm])|(o[nm]==0))[np.isfinite(ref[nm])&(ref[nm]!=0)].any() else "closed where unit 1 is open" if (np.isinf(ref[nm])|(ref[nm]==0)).any() else "other number"); C[kk]=C.get(kk,0)+1
            if not d: print(s,lat,"al",al,"theta %.2g"%th,"unit",k,nm,o[nm],"unit 1:",ref[nm],flush=True)
print(C)
