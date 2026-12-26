"""Units inspected, beside the parent: estimates, label, time of fit and save; what the check on request says, against a wider search of my own."""
import numpy as np,warnings,surpyval as sp,time,sys
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
from scipy.optimize import minimize
warnings.simplefilter("ignore"); full=sys.argv[1]=="1"
for s in range(9):
    r=np.random.default_rng([9020,s]); G=[4,8,20,3,12,60,6,30,5][s]; k=[3,4,5,6,2,6,8,12,4][s]; g=np.repeat(np.arange(G),k); th=[.5,1,.3,0,2,.5,0,1,3][s]; u=r.gamma(1/th,th,G)[g] if th else np.ones(G*k)
    x=10*(r.exponential(1,G*k)/u)**.7; w=[3,2,1,5,4,2,3,1,6][s]; lo=np.floor(x/w)*w; X=np.c_[lo,lo+w]; c=np.where(lo>25,1,2); X[c==1]=np.c_[np.full(2,0.)*0] if 0 else X[c==1]; X[c==1,1]=X[c==1,0]=np.minimum(X[c==1,0],30); left=(c==2)&(lo==0); c[left]=-1; X[left,0]=X[left,1]; Z=r.normal(size=(G*k,1)) if s%2 else None
    for d in (sp.Weibull,sp.Exponential):
        for f in ("gamma","lognormal","inverse_gaussian"):
            F=FrailtyFitter.create(d,f); t=time.time()
            try: m=F.fit(X,Z=Z,c=c,groups=g)
            except Exception as e: print(s,d.name,f,"REF",str(e)[:90],"#"); continue
            a=time.time()-t; t=time.time(); m.to_dict(); b=time.time()-t
            print(s,d.name,f,repr(np.asarray(m.params).tolist()),m._neg_ll,m.maximum,"#fit %.2f save %.2f"%(a,b),end=" ")
            if full:
                ex=m.maximum_exists; t=time.time(); q=str(m.maximum_check()); D=m._fit_data; nb=0 if Z is None else 1; kd=d.k
                nl=lambda v:(lambda y:y if np.isfinite(y) else 1e9)(float(F._neg_ll_of(np.r_[np.exp(v[:kd]),v[kd:-1],np.exp(min(v[-1],20))],D,nb)))
                p=np.asarray(m.params,float); best=min(minimize(nl,np.r_[np.log(p[:kd])+j,p[kd:-1],l],method="Nelder-Mead",options=dict(maxiter=1500,xatol=1e-7,fatol=1e-10)).fun for j in (0,.4) for l in (-6,-1,1,3))
                ans=q.split("Answer")[1].split("\n")[0].strip(" :"); print("| exists",ex,"|",ans[:75],"%.1fs"%(time.time()-t),"| search better by %.2e"%(m._neg_ll-best),"WRONG" if "proven" in ans and "best" in ans and best<m._neg_ll-1e-6 else "",end="")
            print(flush=True)
