"""The chances of the two causes over a window from 0 add up to 1 - S: how far off, by the smaller shape."""
import sys,json,numpy as np,warnings,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.competing_risks.parametric import _interval_likelihood as J
r=np.random.default_rng(20461251); out=[]
L=["Weibull","LogLogistic","LogNormal","Gamma","ExpoWeibull","Normal"]
for k in range(1500):
    names=[L[int(v)] for v in r.integers(0,6 if k%2 else 1,2)] if k%4 else ["Weibull","Weibull"]
    def par(n):
        s=10**r.uniform(-3.3,.7); q=[float(10**r.uniform(-1,2)),s] if n in("Weibull","LogLogistic") else [float(r.normal(1,2)),1/s] if n=="LogNormal" else [s,float(10**r.uniform(-2,1))] if n=="Gamma" else [float(10**r.uniform(-1,2)),s,float(r.uniform(.3,3))] if n=="ExpoWeibull" else [float(r.normal(3,3)),float(r.uniform(.5,4))]
        return q,s if n!="Normal" else 1.
    (p,s1),(q,s2)=par(names[0]),par(names[1]); x=float(10**r.uniform(-1,1.3)); D=[getattr(sp,n) for n in names]
    try:
        lo=-np.inf; d=J.prepare(["a","b"],D,np.array([[lo,x]]*2),np.array([-1,-1]),np.ones(2),np.array(["a","b"],dtype=object),np.array([[-np.inf,np.inf]]*2)); th=np.concatenate([p,q]); d.adapt(th); sp_=J.split(th,d.sizes)
        tot=sum(float(J.window_probability(i,d.rows[i],d,sp_)[0]) for i in (0,1)); right=-np.expm1(-sum(float(np.ravel(D[i].Hf(np.array([x]),*v))[0]) for i,v in enumerate((p,q))))
        out.append(["-".join(sorted(names)),min(s1,s2),max(s1,s2),abs(tot/right-1),tot,right])
    except Exception as e: out.append(["-".join(sorted(names)),min(s1,s2),max(s1,s2),None,type(e).__name__+str(e)[:60],None])
json.dump(out,open(sys.argv[2],"w"))
