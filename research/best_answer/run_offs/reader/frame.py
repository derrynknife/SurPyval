"""_Frame by itself, against my own likelihood in mpmath; round trip; derivative; units."""
import sys,warnings,numpy as np,mpmath as mp,surpyval as sp
sys.path.insert(0,"../wt"); from back import data; warnings.simplefilter("ignore"); np.seterr(all="ignore"); mp.mp.dps=60
from surpyval.univariate.regression import _rare_groups as G
from surpyval.univariate.regression.kinds import *
KD={"WPH":(PROPORTIONAL_HAZARD,sp.Weibull),"ExpPH":(PROPORTIONAL_HAZARD,sp.Exponential),"GumPH":(PROPORTIONAL_HAZARD,sp.Gumbel),"POLL":(PROPORTIONAL_ODDS,sp.LogLogistic),"LogisPO":(PROPORTIONAL_ODDS,sp.Logistic),"WAFT":(ACCELERATED_FAILURE_TIME,sp.Weibull),"ExpAFT":(ACCELERATED_FAILURE_TIME,sp.Exponential),"LLAFT":(ACCELERATED_FAILURE_TIME,sp.LogLogistic)}
def surv(name,p,Z):
    e=mp.exp(sum(mp.mpf(float(b))*mp.mpf(float(z)) for b,z in zip(p[-len(Z):],Z))); a=mp.mpf(float(p[0])); 
    k=mp.mpf(float(p[1])) if name[:3]!="Exp" else 1
    def lH(x):   # log H (sev) or log odds of failing (log), and hazard side
        x=mp.mpf(float(x))
        if name in("WPH","WAFT","POLL","LLAFT"): z=k*mp.log(x*(e if "AFT" in name else 1)/a)
        elif name=="ExpPH" or name=="ExpAFT": z=mp.log(a*x*e)
        else: z=(x-a)/k
        if name in("WPH","GumPH"): z+=mp.log(e)
        if name in("POLL","LogisPO"): z-=mp.log(e)
        return z
    sev=name[0]=="W" or name[:3] in("Exp","Gum"); 
    lg=name not in("GumPH","LogisPO")
    def S(x): return mp.mpf(0) if x==np.inf else mp.mpf(1) if x==-np.inf or (lg and x<=0) else (mp.exp(-mp.exp(lH(x))) if sev else 1/(1+mp.exp(lH(x))))
    def F(x): return mp.mpf(1) if x==np.inf else mp.mpf(0) if x==-np.inf or (lg and x<=0) else (-mp.expm1(-mp.exp(lH(x))) if sev else 1/(1+mp.exp(-lH(x))))
    def gap(l,r): 
        a_=S(l)-S(r); b_=F(r)-F(l); return a_ if S(l)<.5 else b_
    def f(x):
        z=lH(x); dz=(k/mp.mpf(float(x))) if lg else 1/k
        return mp.exp(z-mp.exp(z))*dz if sev else mp.exp(z)/(1+mp.exp(z))**2*dz
    return gap,f
def ll(name,p,k):
    X=np.asarray(k["x"],float); X=X if X.ndim==2 else np.c_[X,X]; m=len(X); tl=k.get("tl",np.full(m,-np.inf)); tr=k.get("tr",np.full(m,np.inf)); t=mp.mpf(0)
    for i in range(m):
        g,f=surv(name,p,k["Z"][i]); c=k["c"][i]
        num=f(X[i,0]) if c==0 else g(X[i,0],tr[i]) if c==1 else g(tl[i],X[i,1]) if c==-1 else g(X[i,0],X[i,1])
        t+=int(k["n"][i])*(mp.log(num)-mp.log(g(tl[i],tr[i])))
    return float(t)
worst={}
for s in range(9000,9160):
    k,r=data(s); d=k["Z"].shape[1]
    for name,(kind,dist) in KD.items():
        D=sp.SurpyvalData(x=k["x"],c=k["c"],n=k["n"],tl=k.get("tl"),tr=k.get("tr")); D.add_covariates(k["Z"])
        fr=G._frame(kind,dist,D)
        if fr is None: continue
        for far in (1,8):
            p=[np.exp(r.normal()*.5+1.5)] if name[:3]!="Exp" else [np.exp(-1.5+r.normal()*far)]
            if name[:3]!="Exp": p.append(np.exp(r.normal()*.8*(1 if far==1 else 2)))
            p=np.r_[p,r.normal(size=d)*far*.7]
            a=ll(name,p,k); b=G.log_likelihood_with_care(kind,dist,D,p); u=fr.point(p); q=fr.params(u); 
            w=worst.setdefault((name,far),[0,0,0,0,0]); w[0]+=1; e=abs(a-b)/max(1,abs(a)); e=e if np.isfinite(e) else 9e9
            w[1]=max(w[1],e); w[2]=max(w[2],np.max(np.abs(np.array(q)/p-1)))
            W=fr.along(); v,g=W(u); num=np.array([(W(u+1e-5*o)[0]-W(u-1e-5*o)[0])/2e-5 for o in np.eye(len(u))]); num[-1]*=not fr.held
            w[3]=max(w[3],np.max(np.abs(num-g))/(1+np.max(np.abs(g))))
            if e>1e-9: w[4]+=1; w[4]<4 and print(s,name,far,a,b,p.tolist())
for x in worst.items(): print(*x)
