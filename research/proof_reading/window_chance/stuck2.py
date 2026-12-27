"""Fits that are still "unverified": can a plain search go on from the end? And the one that ends lower, by one likelihood."""
import json,warnings,collections,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); from scipy.optimize import minimize
from autograd import grad
from surpyval.univariate.competing_risks.parametric import _interval_likelihood as J
A,B=json.load(open("v_wn.json")),json.load(open("v_ss.json")); C=collections.Counter()
for p,q in zip(A,B):
    if q[2]!="unverified": continue
    x,e,c=q[7:]; ks=sorted(q[4]); D=getattr(sp,q[1]); d=J.prepare(ks,[D]*2,np.array(x),np.array(c),np.ones(len(c)),np.array(e,dtype=object),np.array([[-np.inf,np.inf]]*len(c))); th=np.concatenate([q[4][k] for k in ks])
    pos=np.array([D.bounds[j%2][0]==0 for j in range(4)]); 
    def f(u):
        t=np.where(pos,np.exp(np.clip(u,-700,700)),u)
        with np.errstate(all="ignore"):
            try: d.adapt(t); v=float(J.neg_ll(t,d))
            except Exception: return 1e9
        return v if np.isfinite(v) else 1e9
    u=np.where(pos,np.log(th),th); at=f(u); d.adapt(th); g=np.asarray(grad(lambda t:J.neg_ll(t,d))(th)); o=minimize(f,u,method="Nelder-Mead",options=dict(maxiter=1,xatol=1e-7,fatol=1e-9)); up=at-o.fun; k=(q[1],"a scale at the smallest number" if min(abs(th[0]),abs(th[2 if q[1]!="Gamma" else 3]))<1e-300 or (q[1]=="Gamma" and min(th[1],th[3])<1e-300) else "scales ordinary","slope a number" if np.all(np.isfinite(g)) else "SLOPE NOT A NUMBER","goes on by more than 0.01" if up>1e9 else "no higher"); C[k]+=1
    if up>1e9 and C[k]<3: print(q[0],q[1],at,"->",o.fun,"from",th,"to",np.where(pos,np.exp(o.x),o.x),"slope",g)
    if q[0]==89: v=[]; [(d.adapt(np.concatenate([z[4][k] for k in ks])),v.append(float(J.neg_ll(np.concatenate([z[4][k] for k in ks]),d)))) for z in (p,q)]; print("89 by one likelihood: before",v[0],"now",v[1])
[print(v,k) for k,v in C.most_common()]
