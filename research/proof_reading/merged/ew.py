"""ExpoWeibull, rows about one age: what is said on two trees, and members against the limit."""
import sys,json,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.parametric._maximum_exists import read_data
from scipy.optimize import minimize
out=[]; F=lambda v,q:sp.ExpoWeibull.ff(np.array([v]),*q)[0]
def ll(q,x,c,n):
    t=0
    for (a,b),k,w in zip(x,c,n):
        with np.errstate(all="ignore"): t+=w*(sp.ExpoWeibull.log_df(np.array([a]),*q)[0] if k==0 else np.log(F(a,q)) if k==-1 else sp.ExpoWeibull.log_sf(np.array([a]),*q)[0] if k==1 else np.log(F(b,q)-F(a,q)))
    return t if np.isfinite(t) else -1e9
for i in range(int(sys.argv[2])):
    r=np.random.default_rng([20461240,i]); n=int(r.integers(1,6)); c=r.choice([-1,1,2,0],n,p=[.35,.35,.25,.05]); x=[]
    for k in c:
        a=5. if r.random()<.75 else float(r.integers(3,8)); x.append((a,a) if k!=2 else ((a,a+float(r.integers(1,4))) if r.random()<.5 else (a-float(r.integers(1,3)),a)))
    w=r.integers(1,4,n); rec=[i,x,c.tolist(),w.tolist()]
    for nm in ("ExpoWeibull","Weibull","GeneralizedGamma","LogNormal","Gumbel"):
        try: m=getattr(sp,nm).fit(np.array(x),c=c,n=w); rec.append([m.maximum,-float(m.neg_ll())])
        except Exception as e: rec.append([type(e).__name__,str(e)])
    try: a=read_data(sp.ExpoWeibull,sp.SurpyvalData(np.array(x),c,w)); rec.append(None if a is None else [a.refusal is not None,bool(a.level),None if a.limit is None else float(a.limit.log_likelihood)])
    except Exception as e: rec.append([type(e).__name__])
    if len(sys.argv)>3:
        best=-1e9
        for b in (1,5,30):
            for mu in (.5,1,3):
                o=minimize(lambda t:-ll((np.exp(t[0]),np.exp(np.clip(t[1],-3,4.5)),np.exp(np.clip(t[2],-3,3))),x,c,w),[np.log(5),np.log(b),np.log(mu)],method="Nelder-Mead",options=dict(maxiter=500)); best=max(best,-o.fun)
        rec.append(best)
    out.append(rec)
json.dump(out,open(sys.argv[1],"w"))
