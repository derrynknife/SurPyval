"""How many steps the first search takes, by where the fit ended: the samples
of hard.py. `python steps.py PART OF`."""
import sys,json,collections,signal,warnings; warnings.simplefilter("ignore")
src=open(__file__.replace("steps.py","hard.py")).read().split("for k,(tag,f,X,Z,C,kw)")[0]; exec(src)
import surpyval.univariate.regression._fit_skeleton as sk
seen=[]; real=sk.preconditioned_bfgs
def counted(*a,**k): r=real(*a,**k); seen.append((k.get("options") or {}).get("maxiter") and int(r.nit)); return r
sk.preconditioned_bfgs=counted
for k,(tag,f,X,Z,C,kw) in enumerate(fits()):
    if k%of!=part or "scales 3" in tag or "GAFT" in tag: continue
    seen.clear(); signal.alarm(45)
    try: m=f.fit(X,Z=Z,c=C,**kw).maximum
    except Late: m="late"
    except Exception as e: m=type(e).__name__
    finally: signal.alarm(0)
    print(json.dumps([m,max([v for v in seen if v] or [0]),tag]),flush=True)
