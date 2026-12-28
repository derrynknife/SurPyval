import sys,warnings; warnings.simplefilter("ignore")
R=sys.argv[1]; sys.argv=["x","0","1"]
src=open(R).read().split("    for nm,f in F.items()")[0].replace("for s in range(60):","for s in [38]:"); exec(src)
import surpyval.univariate.regression._fit_skeleton as sk
real=sk.preconditioned_bfgs
def seen(*a,**k): r=real(*a,**k); print("  search",(k.get("options") or {}).get("maxiter"),"steps",r.nit,"fun %.6f"%r.fun,r.success); return r
sk.preconditioned_bfgs=seen
for cap in (sk._LAST_STEPS if hasattr(sk,"_LAST_STEPS") else None,200,1000):
    if cap: sk._LAST_STEPS=cap
    m=F["LNPH"].fit(x,Z=Z,c=c,**kw); print("polish cap",cap,m.maximum,"%.6f"%m.neg_ll(),m.params[:3])
    if not hasattr(sk,"_LONG"): break
