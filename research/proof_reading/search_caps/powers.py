"""Powers of one covariate, and near copies: good fits whose first search is
long. Seeds 0..59 fixed. `python powers.py PART OF [DONE]`."""
import json,sys,time,warnings,signal,numpy as np,surpyval as sp
part,of=int(sys.argv[1]),int(sys.argv[2]); DONE={json.loads(v)[0] for v in open(sys.argv[3]) if v.endswith("]\n")} if len(sys.argv)>3 else set()
F={"LNPO":sp.PO(sp.LogNormal),"LLPO":sp.PO(sp.LogLogistic),"LNPH":sp.PH(sp.LogNormal),"NAFT":sp.AFT(sp.Gamma),"WPO":sp.PO(sp.Weibull),"GPO":sp.PO(sp.Gamma)}
def ring(*a): raise TimeoutError()
signal.signal(signal.SIGALRM,ring)
for s in range(60):
    if s%of!=part: continue
    r=np.random.default_rng([63,s]); n=int(r.choice([100,300,1000])); d=int(r.integers(4,8)); lo=float(r.choice([0,5,20])); u=r.uniform(lo,lo+float(r.choice([1,4,10])),n)
    Z=np.column_stack([u**k for k in range(1,d+1)]) if s%3 else np.column_stack([u+r.normal(size=n)*10.**-k for k in range(1,d)])
    x=50*r.weibull(1.6,n)*np.exp(-.5*(u-u.mean())/u.std()); q=np.quantile(x,.7); c=(x>q).astype(int); x=np.minimum(x,q); kw={"tl":np.where(r.random(n)<.5,x*r.uniform(0,.9,n),0)} if s%2 else {}
    for nm,f in F.items():
        tag=f"{s} {nm} n={n} d={d}"
        if tag in DONE: continue
        t=time.time(); signal.alarm(80)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: m=f.fit(x,Z=Z,c=c,**kw); out=[m.maximum,float(m.neg_ll()),[float(v) for v in m.params]]
            except TimeoutError: out=["LATE",None,None]
            except Exception as e: out=["!"+type(e).__name__,None,str(e)[:200]]
            finally: signal.alarm(0)
        print(json.dumps([tag,*out,sorted(str(a.message)[:300] for a in w),round(time.time()-t,2)]),flush=True)
