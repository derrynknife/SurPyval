"""Small samples of whole numbers: which fits that pass the checks have a direction along which the likelihood never falls."""
import sys,json,warnings
import numpy as np, surpyval as sp
from peaks import runs_off
np.seterr(all="ignore")
lo,hi=int(sys.argv[1]),int(sys.argv[2])
for s in range(lo,hi):
    r=np.random.default_rng(40000+s); n=int(r.integers(4,10)); p=int(r.integers(1,4)); x=r.integers(1,8,n).astype(float); tl=np.array([r.integers(0,v) for v in x]).astype(float) if s%2 else None
    c=(r.random(n)<.25).astype(int); c[0]=0; Z=r.integers(-1,2,(n,p)).astype(float) if s%3 else np.round(r.normal(size=(n,p)),1)
    if s%5==0: Z=Z*1e6
    if np.linalg.matrix_rank(Z-Z.mean(0))<p: continue
    out=runs_off(x,c,Z,tl,False)
    for q in ("CoxPH","ProportionalOdds","WeibullPH","WeibullAFT","LogNormalPO","ExponentialPH"):
        for name,kw in (("plain",{}),("0",dict(penalizer=0.)),("1e-14",dict(penalizer=1e-14)),("1e-8",dict(penalizer=1e-8)),("group",dict(penalizer=1e-13,penalty_groups=[0]*p))):
            if name=="group" and q!="CoxPH": continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    m=getattr(sp,q).fit(x,Z,c=c,**({} if tl is None else dict(tl=tl)),**kw); b=getattr(m,"beta",None); b=np.ravel(b if b is not None else np.asarray(m.params)[-p:]); o=dict(max=m.maximum,b=[float(v*u) for v,u in zip(b,Z.std(0))],nll=float(m.neg_ll() if callable(m.neg_ll) else m.neg_ll))
                except Exception as e: o=dict(max="RAISES "+type(e).__name__,b=[],nll=None)
            o.update(q=q,pen=name,s=s,out=out); print(json.dumps(o),flush=True)
