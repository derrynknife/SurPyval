import sys,json,warnings
import numpy as np, surpyval as sp
from scipy.optimize import linprog
warnings.simplefilter("ignore"); np.seterr(all="ignore")
KIND=("plain","big","tiny unit","huge unit","hardly varies","alike","many","rare","late entry","small","levels")
def data(s):
    r=np.random.default_rng(9000+s); k=KIND[s%len(KIND)]; n={"many":20000,"small":int(r.integers(4,8)),"late entry":int(r.integers(5,10)),"levels":int(r.integers(5,12))}.get(k,int(r.choice([30,100,400]))); p=int(r.integers(1,4))
    Z=r.normal(size=(n,p)); b=r.normal(size=p)*(5. if k=="big" else .6)
    if k in("small","late entry","levels"): Z=r.integers(-1,2,(n,p)).astype(float)
    if k=="alike" : p=2; z=r.normal(size=n); Z=np.c_[z,z+10.**-r.integers(2,6)*r.normal(size=n)]; b=np.array([.5,.2])
    x=np.exp(-Z@b/1.5+r.gumbel(size=n)*-.66)*10
    if k in("small","late entry","levels") : x=r.integers(1,8,n).astype(float)
    x=np.round(x,3)+.001; c=(r.random(n)<(.97 if k=="rare" else .25)).astype(int); c[:2]=0; tl=None
    if k=="late entry": tl=np.floor(x*r.random(n)); tl=np.minimum(tl,x-1.); tl=np.maximum(tl,0)
    u={"tiny unit":1e-8,"huge unit":1e8}.get(k,1.); Z=Z*u
    if k=="hardly varies": Z=5000.+Z*1e-5
    return k,x,c,Z,tl
def runs_off(x,c,Z,tl,odds):
    """A direction along which Cox's partial likelihood (or the odds model's) never falls, by a linear programme: True, False."""
    Z=(Z-Z.mean(0))/np.where(Z.std(0)>0,Z.std(0),1); p=Z.shape[1]; A=[]
    ev=np.flatnonzero(c==0)
    for e in ev:
        risk=np.flatnonzero((x>=x[e])&((tl<x[e]) if tl is not None else True))
        for j in risk:
            if j!=e: A.append(Z[j]-Z[e])
    if not A: return True
    A=np.unique(np.array(A),axis=0); r=linprog(A.sum(0),A_ub=A,b_ub=np.zeros(len(A)),bounds=[(-1,1)]*p,method="highs")
    return bool(r.fun<-1e-7)
MODELS=("CoxPH","ProportionalOdds","WeibullPH","LogNormalAFT","WeibullAFT","LogNormalPO")
if __name__=="__main__":
    lo,hi=int(sys.argv[1]),int(sys.argv[2])
    for s in range(lo,hi):
        k,x,c,Z,tl=data(s); kw={} if tl is None else dict(tl=tl)
        for q in MODELS:
            if k=="many" and q not in("CoxPH","WeibullPH"): continue
            for name,pen in (("plain",None),("0",dict(penalizer=0.)),("1e-10",dict(penalizer=1e-10)),("1e-3",dict(penalizer=1e-3)),("l1 .05",dict(penalizer=.05,l1_ratio=1.)),("strong",dict(penalizer=50.)),("group",dict(penalizer=.02,penalty_groups=[0]*Z.shape[1]))):
                if k=="many" and name in("1e-10","group"): continue
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    try:
                        m=getattr(sp,q).fit(x,Z,c=c,**kw,**(pen or {})); b=getattr(m,"beta",None); b=np.ravel(b if b is not None else np.asarray(m.params)[-Z.shape[1]:]); o=dict(max=m.maximum,b=[float(v) for v in b],nll=float(m.neg_ll() if callable(m.neg_ll) else m.neg_ll))
                    except Exception as e: o=dict(max="RAISES "+type(e).__name__,b=[],nll=None,msg=str(e)[:120])
                o.update(q=q,pen=name,s=s,k=k,sd=[float(v) for v in Z.std(0)]); print(json.dumps(o),flush=True)
