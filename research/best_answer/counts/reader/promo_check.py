"""Theorem 22 by my own integrals: the sign of s, against what the fit says."""
import json,sys,numpy as np
from scipy.optimize import minimize
from collections import Counter
src=open("promo.py").read(); src=src[src.index("def sets"):src.index("for n,d in sets")]; exec(src); D=dict(sets()); C=Counter()
z,w=np.polynomial.legendre.leggauss(80)
def integ(f,X,sub=60):  # over (0,X) with x=X e^{-t}
    t=np.linspace(0,60,sub+1); m=(t[1:]+t[:-1])/2; h=np.diff(t)/2; T=(m[:,None]+h[:,None]*z); x=X*np.exp(-T); return np.sum(h[:,None]*w*f(x)*x)
F={"Rayleigh":(None,lambda x:x*x,lambda x:np.log(x)),"Gamma":(np.log,lambda x:x,lambda x:-np.log(x)),"LogNormal":(np.log,lambda x:np.log(x)**2,lambda x:-np.log(x)),"InverseGaussian":(lambda x:-1/x,lambda x:x,lambda x:-1.5*np.log(x))}
for r in map(json.loads,open("promo_new.json")):
    if r["f"] not in F: continue
    d=D[r["name"]]; x=np.asarray(d["x"],float); c=np.asarray(d["c"])
    if "tl" in d or x.ndim==2 or not (c==0).any() or not np.isin(c,(0,1)).all(): continue
    if np.unique(x[c==0]).size<2 and r["f"]!="Rayleigh": continue
    u=np.median(x); x=x/u; a,g,h=F[r["f"]]; f=c==0; R=f.sum()
    if a is None: p=0; A=lambda x:0*x
    else: A=a
    def cum(p,fn=lambda x:1.): return np.array([integ(lambda y:fn(y)*np.exp(p*A(y)+h(y)),X) for X in x])
    if a is not None:
        obj=lambda lp:-(np.exp(lp[0])*A(x[f]).sum()-R*np.log(cum(np.exp(lp[0])).sum()))
        m=min((minimize(obj,[s],method="Nelder-Mead",options=dict(xatol=1e-10,fatol=1e-13)) for s in (-1.,0.5,2.)),key=lambda m:m.fun); p=np.exp(m.x[0])
    k=np.log(R/cum(p).sum()); s=np.exp(k)*cum(p,g).sum()-g(x[f]).sum(); s/=abs(g(x[f])).sum()
    none="err" in r and r["err"]=="NoFiniteMaximumError"; C[(r["f"],"refused" if none else r.get("max",r.get("err")),"s>0" if s>0 else "s<=0")]+=1
    if none==(s>0): print("DISAGREE",r["name"],r["f"],s,r.get("msg","")[:120],r.get("max"))
    if abs(s)<1e-3: print("near",r["name"],r["f"],s,r.get("max") or r["err"])
for k,v in sorted(C.items()): print(k,v)
