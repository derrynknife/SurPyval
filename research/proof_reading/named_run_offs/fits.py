"""Regressions on small and awkward samples, the refusals before the search
put aside: verdict, likelihood, words, standard errors. Seeds 0..239 fixed."""
import json,sys,re,time,warnings,numpy as np,surpyval as sp
from surpyval.utils.no_maximum import fit_anyway
k=int(sys.argv[1]); K=[sp.PH,sp.AFT,sp.PO]; F=[sp.Weibull,sp.LogNormal,sp.LogLogistic,sp.Gamma]
def case(s):
    r=np.random.default_rng([2121,s]); n=int(r.integers(6,26)); p=int(r.integers(1,4))
    Z=np.column_stack([r.integers(0,2,n).astype(float) if r.random()<.6 else r.normal(size=n) for _ in range(p)])
    b=r.normal(0,1.5,p); x=10*r.weibull(r.uniform(.6,4),n)*np.exp(-Z@b/2); c=np.zeros(n,int); kw={}
    kind=s%5
    if kind in (1,3): q=np.quantile(x,r.uniform(.2,.8)); c[x>q]=1; x=np.minimum(x,q)
    if kind in (2,3): kw["tl"]=x*r.uniform(0,.98,n)
    if kind==4:
        lo=np.floor(x/4)*4; x=np.column_stack([lo,lo+4]); c=np.full(n,2)
    if s%7==0 and kind<4: x=np.round(x)+1; kw={}
    if s%11==0 and kind<4: x=np.where(Z[:,0]>np.median(Z[:,0]),11.,x)*1.; kw={}
    return x,c,Z,kw
if __name__=="__main__":
  for s in range(240):
    if s%4!=k: continue
    x,c,Z,kw=case(s)
    for m in (0,1,2):
        f=K[m](F[(s//5+m)%4]); t=time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                with fit_anyway(): M=f.fit(x,Z=Z,c=c,**kw)
                with np.errstate(all="ignore"): se=np.sqrt(np.diag(np.atleast_2d(M.covariance()))) if M.covariance() is not None else []
                r=[M.maximum,float(M.neg_ll()),[float(v) for v in M.params],[None if not np.isfinite(v) else float(v) for v in se]]
            except Exception as e: r=["!"+type(e).__name__,None,str(e)[:200],None]
        t=time.time()-t; said=" ".join(str(a.message) for a in w if "ax" in str(a.message)); named=re.findall(r"coefficient\(s\) (\[[^\]]*\])",said)[:1]
        print(json.dumps([f"{s} {f._repr_name()}",*r,named,round(t,2),said[:300]]),flush=True)
