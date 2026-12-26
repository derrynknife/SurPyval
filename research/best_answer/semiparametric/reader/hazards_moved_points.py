# hazards: the gap at moved points against the fit; no more than 1e-6 kept
import sys,time,warnings,numpy as np,surpyval as sp
from collections import Counter
from own import PH,exact; from gen import make
from surpyval.univariate.regression.proportional_hazards import _concave_baseline as B
warnings.simplefilter("ignore"); np.seterr(all="ignore")
real=B.shortfall; got={}
def spy(*a): got["a"]=a; return real(*a)
B.shortfall=spy
rng=np.random.default_rng(int(sys.argv[1])); C=Counter(); bad=[]; t0=time.time(); hot=Counter()
while time.time()-t0<50:
    late=rng.random()<.5; K=int(rng.integers(1,3)); q=int(rng.integers(1,3)); xl,xr,c,tl,Z,n,e=make(rng,late,K,q); kw=dict(tl=tl) if late else {}
    if K>1: kw["e"]=np.where(e<0,None,np.array(["a","b"])[np.maximum(e,0)]).astype(object)
    got.clear()
    try: m=(sp.CoxPH if K>1 else sp.IntervalCoxPH).fit(np.column_stack([xl,xr]),Z,c=c,n=n,**kw)
    except Exception: continue
    if not got or m.maximum!="verified": continue
    rows,z,b,d=got["a"]; copy=lambda r:r._replace(cause=r.cause.copy())
    b=np.atleast_2d(b); D=np.atleast_2d(d)
    base=B._log_likelihood(copy(rows),z,b,np.where(rows.allowed,D if D.shape[1]==rows.allowed.shape[1] else np.column_stack([D,np.zeros(len(D))]),0.))
    C["fits"]+=1; C["base finite"]+=np.isfinite(base)
    if np.isfinite(base) and abs(base-m.log_likelihood)>1e-8*(1+abs(base)): C["base differs"]+=1; hot[str((K,late))]+=1
    for h in (1e-7,1e-5,1e-4,1e-3,.1,1.):
        b2=b+rng.normal(size=b.shape)*h; d2=np.asarray(d)*np.exp(rng.normal(size=np.shape(d))*h) if rng.random()<.7 else np.asarray(d)
        g=real(copy(rows),z,b2,d2)
        if g is None: continue
        dd=np.atleast_2d(d2); dd=dd if dd.shape[1]==rows.allowed.shape[1] else np.column_stack([dd,np.zeros(len(dd))])
        v=B._log_likelihood(copy(rows),z,b2,np.where(rows.allowed,dd,0.)); C["moved, proven",h]+=1
        if np.isfinite(v) and np.isfinite(base) and base>v+g+1e-10*(1+abs(v)): bad.append((h,base-v,g,xl.tolist(),xr.tolist(),c.tolist(),tl.tolist(),Z.tolist(),n.tolist(),e.tolist()))
print(sys.argv[1],{str(a):int(b) for a,b in C.items()},dict(hot),"bad",len(bad)); [print(str(b)[:500]) for b in bad[:3]]
